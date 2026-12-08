// Certified-exact greedy token selection over the unembedding.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Picks each row's greedy token without the full `[R, vocab]` product, and proves it equal to the
/// token of the full product (`softcap(rowProduct(h, W))`, first index of the maximum).
///
/// 1. A 16-level symmetric Gaussian Lloyd-Max int4 proxy (`G = 32`, `uint8` scales + FP32 `rowScale`)
///    bounds every row's FP32 product `|a_j - q_j·h| <= c_j ‖h‖` with
///    `c_j = ‖w_j - q_j‖ + γ(‖q_j‖ + ‖w_j‖)` through monotone softcap envelopes. Greedy mode tracks
///    proxy argmax `j*` and evaluates `softcap(rowProduct(h, w_{j*}))` exactly (1 MMA tile/row)
///    for a 2x tighter `1×` radius.
/// 2. Rows reaching the best lower bound are re-bounded with int8; remaining rows get exact logits
///    from the `rowProduct` MMA tile and the first maximum is returned.
public final class Inkling2CertifiedHead: @unchecked Sendable {
    public let rows: Int
    public let columns: Int
    let weight: MLXArray
    let codes4: MLXArray
    let scales4: MLXArray
    let rowScale4: MLXArray
    let bound4: MLXArray
    let codes8: MLXArray
    let scales8: MLXArray
    let bound8: MLXArray
    private struct ShortlistQ4 {
        let list: MLXArray
        let codes4: MLXArray
        let scales4: MLXArray
        let rowScale4: MLXArray
    }
    private let shortlistQ4Lock = NSLock()
    private var cachedShortlistQ4: ShortlistQ4?
    private static let dsparkQ4Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["INKLING2_CERTIFIED_DSPARK_Q4"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// The engine's softcap of every bf16 logit, and its monotone envelopes.
    public let softcapEnvelope: Envelope
    let softcapTable: MLXArray
    let lowerEnvelope: MLXArray
    let upperEnvelope: MLXArray
    /// Number of bf16 grid steps where the GPU softcap decreases (8 on M5: |x| in 236 ... 249).
    public let softcapDecreasingSteps: Int

    public static let group = 64
    /// Exact-stage threadgroups; tiles beyond them loop (grid stride).
    static let exactThreadgroups = 64
    /// Stage-2 simdgroups; list rows beyond them loop.
    static let listSimdgroups = 1024
    /// Stage-2 threadgroups of the MMA proxy; list tiles beyond them loop.
    static let listTileGroups = 256

    public struct Selection {
        /// `[R]` int32 tokens.
        public let tokens: MLXArray
        /// `[R]` int32: 1 where the row's full logits would hold a NaN (the engine's non-finite rule).
        public let nonFinite: MLXArray
        /// `[2]` uint32: rows re-bounded by the int8 proxy, rows given exact logits (union over R).
        public let candidateCounts: MLXArray
    }

    /// A map of bf16 values tabulated on all 65,536 bf16 bit patterns, with monotone envelopes, so
    /// bounds `l <= x <= u` on a bf16 value become bounds `lower[l] <= map(x) <= upper[u]` even
    /// where the map (as the GPU evaluates it) is not monotone.
    public struct Envelope: @unchecked Sendable {
        /// `[65536]` float32: the map at every bf16 bit pattern.
        public let table: MLXArray
        /// `[65536]` float32, non-decreasing along the bf16 order (±infinity included): the
        /// minimum of the map over every non-NaN value at or above the pattern's value. NaN at
        /// NaN patterns.
        public let lower: MLXArray
        /// `[65536]` float32, non-decreasing: the maximum of the map over every non-NaN value at or
        /// below the pattern's value. NaN at NaN patterns.
        public let upper: MLXArray
        /// Steps along the bf16 order where the map decreases.
        public let decreasingSteps: Int

        /// Tabulates `transform`, which receives all 65,536 bf16 values as one bf16 `[65536]`
        /// array and must apply the consumer's own ops (same dtypes, same order), so the table
        /// holds exactly what the consumer computes. The result is stored as float32 (exact for
        /// bf16, f16 and f32 results).
        public init(_ transform: (MLXArray) -> MLXArray) {
            let grid = MLXArray(Array(UInt16(0) ... UInt16.max), [65536]).view(dtype: .bfloat16)
            let table = transform(grid).asType(.float32)
            eval(table)
            let f = table.asArray(Float.self)
            let values = grid.asType(.float32).asArray(Float.self)
            // Every non-NaN value, ±infinity included: a bound that rounds to ±infinity still
            // gets a finite or infinite envelope value, never NaN.
            let ordered = (0 ..< 65536).filter { !values[$0].isNaN }
                .sorted { values[$0] < values[$1] || (values[$0] == values[$1] && $0 < $1) }
            var down = [Float](repeating: .nan, count: 65536)
            var up = [Float](repeating: .nan, count: 65536)
            var running = -Float.infinity
            var decreasing = 0
            for (i, index) in ordered.enumerated() {
                if i > 0, f[index] < f[ordered[i - 1]] { decreasing += 1 }
                running = max(running, f[index])
                up[index] = running
            }
            running = .infinity
            for index in ordered.reversed() {
                running = min(running, f[index])
                down[index] = running
            }
            self.table = table
            self.lower = MLXArray(down, [65536])
            self.upper = MLXArray(up, [65536])
            self.decreasingSteps = decreasing
            eval(self.lower, self.upper)
        }

        /// The identity on bf16 values: bounds of the bf16-rounded product itself.
        public static func identity() -> Envelope { Envelope { $0 } }
    }

    /// `weight`: the unembedding `[N, K]` bf16 the engine multiplies (K a multiple of 256).
    /// `softcap`: the engine's FP32 logit transform, evaluated here once on every bf16 value.
    public init(weight: MLXArray, softcap: (MLXArray) -> MLXArray) throws {
        guard weight.ndim == 2, weight.dtype == .bfloat16, weight.dim(1) % 256 == 0 else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head needs bf16 [N, K], K % 256 == 0")
        }
        rows = weight.dim(0)
        columns = weight.dim(1)
        self.weight = weight
        let bits = weight.view(dtype: .uint16).asArray(UInt16.self)
        let built = bits.withUnsafeBufferPointer {
            Self.buildProxies($0, rows: weight.dim(0), columns: weight.dim(1))
        }
        (codes4, scales4, rowScale4, bound4) = built.p4
        (codes8, scales8, bound8) = built.p8

        let envelope = Envelope { softcap($0.asType(.float32)) }
        softcapEnvelope = envelope
        softcapTable = envelope.table
        lowerEnvelope = envelope.lower
        upperEnvelope = envelope.upper
        softcapDecreasingSteps = envelope.decreasingSteps
        eval(codes4, scales4, rowScale4, bound4, codes8, scales8, bound8, lowerEnvelope, upperEnvelope)
    }

    // MARK: Proxies

    /// Stage-1 16-level symmetric Gaussian Lloyd-Max int4 (`G = 32`, `uint8` scales + FP32 `rowScale`)
    /// and Stage-2 symmetric int8 (`G = 64`, FP16 scales) with per-row bound constants (rounded up).
    static func buildProxies(_ bits: UnsafeBufferPointer<UInt16>, rows n: Int, columns k: Int) -> (
        p4: (MLXArray, MLXArray, MLXArray, MLXArray), p8: (MLXArray, MLXArray, MLXArray)
    ) {
        let groups4 = k / 32, groups8 = k / group
        var codes4 = [UInt32](repeating: 0, count: n * (k / 8))
        var scales4 = [UInt8](repeating: 0, count: n * groups4)
        var rowScale4 = [Float](repeating: 0, count: n)
        var bound4 = [Float](repeating: 0, count: n)
        var codes8 = [Int8](repeating: 0, count: n * k)
        var scales8 = [Float16](repeating: 1, count: n * groups8)
        var bound8 = [Float](repeating: 0, count: n)
        // Proxy sums: own FMA chains (RNE). Exact sums: MMA accumulation, budgeted at 4 ulp-halves.
        let terms = Double(k + 64)
        let gammaProxy = terms * 0x1p-22 / (1 - terms * 0x1p-22)
        let gammaExact = terms * 0x1p-22 / (1 - terms * 0x1p-22)
        codes4.withUnsafeMutableBufferPointer { c4 in
            scales4.withUnsafeMutableBufferPointer { s4 in
                rowScale4.withUnsafeMutableBufferPointer { rs4 in
                    bound4.withUnsafeMutableBufferPointer { b4 in
                        codes8.withUnsafeMutableBufferPointer { c8 in
                            scales8.withUnsafeMutableBufferPointer { s8 in
                                bound8.withUnsafeMutableBufferPointer { b8 in
                                    let pass = ProxyPass(
                                        bits: bits, rows: n, columns: k, gammaProxy: gammaProxy,
                                        gammaExact: gammaExact, codes4: c4, scales4: s4,
                                        rowScale4: rs4, bound4: b4, codes8: c8, scales8: s8,
                                        bound8: b8)
                                    DispatchQueue.concurrentPerform(iterations: (n + 255) / 256) {
                                        pass.run(rowsFrom: $0 * 256, to: min(n, $0 * 256 + 256))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return (
            (
                MLXArray(codes4, [n, k / 8]), MLXArray(scales4, [n, groups4]),
                MLXArray(rowScale4, [n]), MLXArray(bound4, [n])
            ),
            (MLXArray(codes8, [n, k]), MLXArray(scales8, [n, groups8]), MLXArray(bound8, [n]))
        )
    }

    private struct ProxyPass: @unchecked Sendable {
        let bits: UnsafeBufferPointer<UInt16>
        let rows: Int
        let columns: Int
        let gammaProxy: Double
        let gammaExact: Double
        let codes4: UnsafeMutableBufferPointer<UInt32>
        let scales4: UnsafeMutableBufferPointer<UInt8>
        let rowScale4: UnsafeMutableBufferPointer<Float>
        let bound4: UnsafeMutableBufferPointer<Float>
        let codes8: UnsafeMutableBufferPointer<Int8>
        let scales8: UnsafeMutableBufferPointer<Float16>
        let bound8: UnsafeMutableBufferPointer<Float>

        @inline(__always)
        private static func lm16Index(_ ax: Double) -> Int {
            if ax < 0.40234375 {
                if ax < 0.19091796875 { return ax < 0.09423828125 ? 0 : 1 }
                return ax < 0.29296875 ? 2 : 3
            }
            if ax < 0.67578125 { return ax < 0.5263671875 ? 4 : 5 }
            return ax < 0.87890625 ? 6 : 7
        }

        func run(rowsFrom start: Int, to end: Int) {
            let k = columns, groups4 = k / 32, groups8 = k / group, wordsPerRow4 = k / 8
            let pos: (Double, Double, Double, Double, Double, Double, Double, Double) = (
                0.046875, 0.1416015625, 0.240234375, 0.345703125,
                0.458984375, 0.59375, 0.7578125, 1.0
            )
            @inline(__always)
            func posAt(_ i: Int) -> Double {
                switch i {
                case 0: return pos.0; case 1: return pos.1; case 2: return pos.2; case 3: return pos.3
                case 4: return pos.4; case 5: return pos.5; case 6: return pos.6; default: return pos.7
                }
            }
            var w = [Double](repeating: 0, count: k)
            var gs4 = [Double](repeating: 0, count: groups4)
            for row in start ..< end {
                var wn = 0.0
                for i in 0 ..< k {
                    let value = Double(Float(bitPattern: UInt32(bits[row * k + i]) << 16))
                    w[i] = value
                    wn += value * value
                }
                var maxS4 = 0.0
                for g in 0 ..< groups4 {
                    let gStart = g * 32, gEnd = gStart + 32
                    var amax = 0.0, ss = 0.0
                    for i in gStart ..< gEnd { let a = abs(w[i]); amax = max(amax, a); ss += w[i] * w[i] }
                    var bestS = amax, bestE = Double.infinity
                    if amax > 0 && amax.isFinite {
                        for initIdx in 0 ..< 2 {
                            var s = initIdx == 0 ? amax : (ss / 32.0).squareRoot() * 2.7326
                            if !(s > 0) || !s.isFinite { continue }
                            for _ in 0 ..< 2 {
                                let inv = 1.0 / s
                                var num = 0.0, den = 0.0
                                for i in gStart ..< gEnd {
                                    let a = abs(w[i]), lv = posAt(Self.lm16Index(a * inv))
                                    num += a * lv; den += lv * lv
                                }
                                if den > 0 && num > 0 { let ns = num / den; if ns.isFinite { s = ns } }
                            }
                            let inv = 1.0 / s
                            var e = 0.0
                            for i in gStart ..< gEnd {
                                let a = abs(w[i]), df = a - posAt(Self.lm16Index(a * inv)) * s
                                e += df * df
                            }
                            if e < bestE { bestE = e; bestS = s }
                        }
                    } else { bestS = 0.0 }
                    gs4[g] = bestS
                    if bestS.isFinite { maxS4 = max(maxS4, bestS) }
                }
                let rsc: Float = (maxS4 > 0 && maxS4.isFinite) ? Float(maxS4 / 255.0) : 0.0
                rowScale4[row] = rsc
                var err4 = 0.0, qn4 = 0.0
                let rowBase4 = row * wordsPerRow4
                for g in 0 ..< groups4 {
                    let gStart = g * 32
                    let qs = (rsc > 0 && rsc.isFinite)
                        ? max(0, min(255, Int((gs4[g] / Double(rsc)).rounded()))) : 0
                    scales4[row * groups4 + g] = UInt8(qs)
                    let sc = Double(qs) * Double(rsc)
                    if sc > 0 && sc.isFinite {
                        let inv = 1.0 / sc
                        for u in 0 ..< 4 {
                            let b = gStart + u * 8
                            var word: UInt32 = 0
                            for t in 0 ..< 8 {
                                let v = w[b + t], neg = v < 0
                                let idx = Self.lm16Index(abs(v) * inv)
                                let code = UInt32(idx | (neg ? 8 : 0))
                                word |= code << (4 * t)
                                let d = (neg ? -posAt(idx) : posAt(idx)) * sc
                                err4 += (v - d) * (v - d); qn4 += d * d
                            }
                            codes4[rowBase4 + g * 4 + u] = word
                        }
                    } else {
                        for u in 0 ..< 4 { codes4[rowBase4 + g * 4 + u] = 0 }
                        for i in gStart ..< (gStart + 32) { err4 += w[i] * w[i] }
                    }
                }
                var err8 = 0.0, qn8 = 0.0
                for g in 0 ..< groups8 {
                    let gStart = g * group, gEnd = gStart + group
                    var amax = 0.0
                    for i in gStart ..< gEnd { amax = max(amax, abs(w[i])) }
                    var s8 = Float16(Float(amax / 127.0))
                    if !(s8 > 0) || !s8.isFinite { s8 = 1 }
                    let sd8 = Double(s8), inv8 = 1.0 / sd8
                    for i in gStart ..< gEnd {
                        let q = max(-127.0, min(127.0, (w[i] * inv8).rounded()))
                        let iq = q.isFinite ? Int8(q) : 0
                        let d = Double(iq) * sd8
                        codes8[row * k + i] = iq; err8 += (w[i] - d) * (w[i] - d); qn8 += d * d
                    }
                    scales8[row * groups8 + g] = s8
                }
                func constant(_ err: Double, _ qn: Double) -> Float {
                    let c =
                        (err.squareRoot() + gammaProxy * qn.squareRoot()
                            + gammaExact * wn.squareRoot()) * (1 + 1e-6)
                    return c.isFinite ? Float(c).nextUp : .infinity
                }
                bound4[row] = constant(err4, qn4)
                bound8[row] = constant(err8, qn8)
            }
        }
    }

    // MARK: Kernels

    /// Shared helpers for certified proxy bounds, ordered-uint atomic tau max, and 4-bit LM16 /
    /// 8-bit proxy weight loads.
    private static let certifiedHeader = """
        #include <metal_simdgroup_matrix>
        constant ushort INK2_LM16_BF16[16] = {
            0x3D40u, 0x3E11u, 0x3E76u, 0x3EB1u, 0x3EEBu, 0x3F18u, 0x3F42u, 0x3F80u,
            0xBD40u, 0xBE11u, 0xBE76u, 0xBEB1u, 0xBEEBu, 0xBF18u, 0xBF42u, 0xBF80u
        };
        constant half INK2_LM16_F16[16] = {
            0.046875h, 0.1416015625h, 0.240234375h, 0.345703125h, 0.458984375h, 0.59375h, 0.7578125h, 1.0h,
           -0.046875h,-0.1416015625h,-0.240234375h,-0.345703125h,-0.458984375h,-0.59375h,-0.7578125h,-1.0h
        };
        constant float INK2_LM16_F32[16] = {
            0.046875f, 0.1416015625f, 0.240234375f, 0.345703125f, 0.458984375f, 0.59375f, 0.7578125f, 1.0f,
           -0.046875f,-0.1416015625f,-0.240234375f,-0.345703125f,-0.458984375f,-0.59375f,-0.7578125f,-1.0f
        };
        static inline uint ink2_dep_zero(float v) { return as_type<uint>(v) & 0u; }
        static inline uint ink2_dep_zero(ushort v) { return uint(v) & 0u; }
        static inline uint ink2_bf16_to_ord(uint b) {
            return ((b & 0x7FFFu) == 0u) ? (0x7FFFu + (b >> 15)) : ((b & 0x8000u) ? ((~b) & 0xFFFFu) : (b | 0x8000u));
        }
        static inline uint ink2_ord_to_bf16(uint o) {
            return (o == 0x7FFFu) ? 0x0000u : ((o == 0x8000u) ? 0x8000u : ((o & 0x8000u) ? (o & 0x7FFFu) : ((~o) & 0xFFFFu)));
        }
        static inline uint ink2_float_to_ord(float f) {
            if (isnan(f)) return 0u;
            const uint u = as_type<uint>(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }
        static inline float ink2_read_tau(float v) { return v; }
        static inline float ink2_read_tau(uint o) {
            if (o == 0u) return -INFINITY;
            return as_type<float>((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
        }
        static inline void ink2_bound_bits(
            float a, float bnd, float hn, thread uint& lb, thread uint& hb) {
            float l = -INFINITY, h = INFINITY;
            if (isfinite(hn) && isfinite(a)) {
                const float b = bnd * hn, m = (fabs(a) + b) * 1e-6f + 1e-30f;
                l = (a - b) - m; h = (a + b) + m;
                if (isnan(l)) l = -INFINITY;
                if (isnan(h)) h = INFINITY;
            }
            lb = as_type<uint>(l); hb = as_type<uint>(h);
            lb = (lb + 0x7FFFu + ((lb >> 16) & 1u)) >> 16;
            hb = (hb + 0x7FFFu + ((hb >> 16) & 1u)) >> 16;
        }
        static inline __attribute__((always_inline)) void ink2_u4_bf16(
            uint4 u, thread float4& lo, thread float4& hi) {
            lo = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                        as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
            hi = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xFFFF0000u),
                        as_type<float>(u.w << 16), as_type<float>(u.w & 0xFFFF0000u));
        }
        static inline __attribute__((always_inline)) void ink2_reduce_best8(thread uint& oa, thread uint& r) {
            #define RB8(d) { uint oo = simd_shuffle_xor(oa, d), rr = simd_shuffle_xor(r, d); if (oo > oa || (oo == oa && rr > r)) { oa = oo; r = rr; } }
            RB8(2) RB8(4) RB8(16)
            #undef RB8
        }
        template <int QB, int K, typename T, typename C>
        static inline __attribute__((always_inline)) void ink2_load_unpack_half(
            const device C* codes, uint row, int grp, int half_, uint q,
            thread simdgroup_matrix<T, 8, 8>& A0, thread simdgroup_matrix<T, 8, 8>& A1,
            thread simdgroup_matrix<T, 8, 8>& A2, thread simdgroup_matrix<T, 8, 8>& A3) {
            if constexpr (QB == 4) {
                const uint u = ((const device uint*)codes)[size_t(row) * (K / 8) + (grp * 2 + half_) * 4 + q];
                A0.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[u & 15u]); A0.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[(u >> 4) & 15u]);
                A1.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[(u >> 8) & 15u]); A1.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[(u >> 12) & 15u]);
                A2.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[(u >> 16) & 15u]); A2.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[(u >> 20) & 15u]);
                A3.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[(u >> 24) & 15u]); A3.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[u >> 28]);
            } else {
                const uint2 u = ((const device uint2*)codes)[size_t(row) * (K / 8) + (grp * 2 + half_) * 4 + q];
                const char4 c0 = as_type<char4>(u.x), c1 = as_type<char4>(u.y);
                A0.thread_elements()[0] = static_cast<T>(c0.x); A0.thread_elements()[1] = static_cast<T>(c0.y);
                A1.thread_elements()[0] = static_cast<T>(c0.z); A1.thread_elements()[1] = static_cast<T>(c0.w);
                A2.thread_elements()[0] = static_cast<T>(c1.x); A2.thread_elements()[1] = static_cast<T>(c1.y);
                A3.thread_elements()[0] = static_cast<T>(c1.z); A3.thread_elements()[1] = static_cast<T>(c1.w);
            }
        }
        template <typename T>
        static inline __attribute__((always_inline)) void ink2_mma_b4(
            thread simdgroup_float8x8& part,
            simdgroup_matrix<T, 8, 8> A0, simdgroup_matrix<T, 8, 8> A1,
            simdgroup_matrix<T, 8, 8> A2, simdgroup_matrix<T, 8, 8> A3,
            uint4 u, uint4 v, uint sh) {
            simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
            B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh)); B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
            B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh)); B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
            B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh)); B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
            B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh)); B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
            simdgroup_multiply_accumulate(part, A0, B0, part);
            simdgroup_multiply_accumulate(part, A1, B1, part);
            simdgroup_multiply_accumulate(part, A2, B2, part);
            simdgroup_multiply_accumulate(part, A3, B3, part);
        }
        template <int RC, int TM, int K, int N, int ACC_R>
        static inline __attribute__((always_inline)) void ink2_lm16_kloop(
            const device uint* codes, const device uchar* scales, const device bfloat* x,
            uint base, uint lane, thread float (&acc)[TM][ACC_R]) {
            const device uint4* x4 = (const device uint4*)x;
            #pragma clang loop unroll(disable)
            for (int i = 0; i < K / 256; i++) {
                const uint idx = uint(i) * 32u + lane, gIdx = idx >> 2;
                uint us[TM]; float scs[TM];
                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    const uint ri = min(base + uint(t), uint(N - 1));
                    us[t] = codes[size_t(ri) * (K / 8) + idx];
                    scs[t] = float(scales[size_t(ri) * (K / 32) + gIdx]);
                }
                #pragma unroll
                for (int r = 0; r < RC; r++) {
                    float4 xv0, xv1; ink2_u4_bf16(x4[size_t(r) * (K / 8) + idx], xv0, xv1);
                    #pragma unroll
                    for (int t = 0; t < TM; t++) {
                        const uint u = us[t];
                        const half4 w0 = half4(INK2_LM16_F16[u & 15u], INK2_LM16_F16[(u >> 4) & 15u],
                                               INK2_LM16_F16[(u >> 8) & 15u], INK2_LM16_F16[(u >> 12) & 15u]);
                        const half4 w1 = half4(INK2_LM16_F16[(u >> 16) & 15u], INK2_LM16_F16[(u >> 20) & 15u],
                                               INK2_LM16_F16[(u >> 24) & 15u], INK2_LM16_F16[u >> 28]);
                        acc[t][r] = fma(scs[t], dot(float4(w0), xv0) + dot(float4(w1), xv1), acc[t][r]);
                    }
                }
            }
        }
        template <int QB, int K, typename C>
        static inline __attribute__((always_inline)) float ink2_dot_gemv8(
            const device C* codes, uint row, int i, uint lane, float4 xv0, float4 xv1) {
            if constexpr (QB == 4) {
                const uint u = ((const device uint*)codes)[size_t(row) * (K / 8) + i * 32 + lane];
                return fma(INK2_LM16_F32[u & 15u], xv0.x, fma(INK2_LM16_F32[(u >> 4) & 15u], xv0.y,
                       fma(INK2_LM16_F32[(u >> 8) & 15u], xv0.z, INK2_LM16_F32[(u >> 12) & 15u] * xv0.w)))
                     + fma(INK2_LM16_F32[(u >> 16) & 15u], xv1.x, fma(INK2_LM16_F32[(u >> 20) & 15u], xv1.y,
                       fma(INK2_LM16_F32[(u >> 24) & 15u], xv1.z, INK2_LM16_F32[u >> 28] * xv1.w)));
            } else {
                const uint2 b = *((const device uint2*)((const device char*)codes + size_t(row) * K + i * 256 + int(lane) * 8));
                return dot(float4(as_type<char4>(b.x)), xv0) + dot(float4(as_type<char4>(b.y)), xv1);
            }
        }
        """ + "\n"

    /// Fused `upperNorm`: single-pass fast path with exact scaled fallback for extreme magnitudes.
    private static let upperNormKernel = MLXFast.metalKernel(
        name: "inkling2_certified_upper_norm", inputNames: ["x", "liveRows"], outputNames: ["out"],
        source: """
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        if constexpr (HAS_LIVE_ROWS) { if (int(r) >= max(liveRows[0], 1)) { if (tid == 0u) out[r] = 0.0f; return; } }
        const device uint4* row4 = (const device uint4*)(x + size_t(r) * K);
        float peak = 0.0f, ss = 0.0f; uint bad = 0u;
        for (uint i = tid; i < uint(K / 8); i += 256u) {
            float4 v0, v1; ink2_u4_bf16(row4[i], v0, v1);
            const float4 a0 = fabs(v0), a1 = fabs(v1);
            if (any(isnan(v0)) || any(isinf(v0)) || any(a0 > 1e30f) || any(isnan(v1)) || any(isinf(v1)) || any(a1 > 1e30f)) bad = 1u;
            const float4 m = max(a0, a1); peak = max(peak, max(max(m.x, m.y), max(m.z, m.w)));
            ss += dot(v0, v0) + dot(v1, v1);
        }
        peak = simd_max(peak); ss = simd_sum(ss); bad = simd_or(bad);
        threadgroup float smP[8], smS[8]; threadgroup uint smB[8];
        if (lane == 0u) { smP[sg] = peak; smS[sg] = ss; smB[sg] = bad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float p = simd_max(lane < 8u ? smP[lane] : 0.0f), s = simd_sum(lane < 8u ? smS[lane] : 0.0f);
            uint b = simd_or(lane < 8u ? smB[lane] : 0u);
            if (lane == 0u) { smP[0] = p; smS[0] = s; smB[0] = b; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (smB[0] != 0u) { if (tid == 0u) out[r] = INFINITY; return; }
        const float pk = smP[0];
        if (pk == 0.0f) { if (tid == 0u) out[r] = 0.0f; return; }
        if (pk <= 1e15f && pk >= 1e-15f && isfinite(smS[0])) {
            if (tid == 0u) { const float n = sqrt(smS[0]) * 1.001f; out[r] = (isnan(n) || isinf(n)) ? INFINITY : n; }
            return;
        }
        float ss2 = 0.0f;
        for (uint i = tid; i < uint(K / 8); i += 256u) { float4 v0, v1; ink2_u4_bf16(row4[i], v0, v1); v0 /= pk; v1 /= pk; ss2 += dot(v0, v0) + dot(v1, v1); }
        ss2 = simd_sum(ss2); if (lane == 0u) smS[sg] = ss2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) { float tot = simd_sum(lane < 8u ? smS[lane] : 0.0f); if (lane == 0u) { const float n = pk * sqrt(tot) * 1.001f; out[r] = (isnan(n) || isinf(n)) ? INFINITY : n; } }
        """, header: certifiedHeader)

    /// Coalesced LM16-g32 Stage-1 proxy (`R_CONST = 1...4`, `TM = 4, BM = 4`, FP16 LUT, r-outer
    /// `46-62 GPR` g17s / `0 B` spill, `ushort` ordered-bf16 `hi16`, 1 `lower[]` lookup/TG/row,
    /// zero `upper[]` lookups, uniform `HAS_LIVE_ROWS` dynamic row-skip).
    private static let proxyGemvMultiKernel = MLXFast.metalKernel(
        name: "inkling2_certified_proxy_gemv_multi",
        inputNames: ["codes", "scales", "rowScale", "bound", "x", "norm", "lower", "liveRows", "tauBits"],
        outputNames: ["hi"],
        source: """
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint base = (threadgroup_position_in_grid.x * uint(BM) + sg) * uint(TM);
        const int lr = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_CONST) : R_CONST;
        float acc[TM][R_CONST];
        #pragma unroll
        for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = 0.0f;
        if (base < uint(N)) {
            if (!HAS_LIVE_ROWS || lr == R_CONST) { ink2_lm16_kloop<R_CONST, TM, K, N>(codes, scales, x, base, lane, acc); }
            else if (R_CONST >= 4 && lr == 3) { ink2_lm16_kloop<(R_CONST >= 3 ? 3 : 1), TM, K, N>(codes, scales, x, base, lane, acc); }
            else if (R_CONST >= 3 && lr == 2) { ink2_lm16_kloop<(R_CONST >= 2 ? 2 : 1), TM, K, N>(codes, scales, x, base, lane, acc); }
            else { ink2_lm16_kloop<1, TM, K, N>(codes, scales, x, base, lane, acc); }
            #pragma unroll
            for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) if (!HAS_LIVE_ROWS || r < lr) acc[t][r] = simd_sum(acc[t][r]);
        }
        threadgroup uint tgLbOrd[BM * R_CONST]; threadgroup ulong tgBest[BM * R_CONST];
        if (lane == 0u) {
            uint bestLb[R_CONST]; ulong bestPair[R_CONST];
            for (int r = 0; r < R_CONST; r++) { bestLb[r] = 0u; bestPair[r] = 0ull; }
            for (int t = 0; t < TM; t++) {
                const uint ri = base + uint(t);
                if (ri < uint(N)) {
                    const float rsc = rowScale[ri], bnd = bound[ri];
                    for (int r = 0; r < R_CONST; r++) {
                        if (!HAS_LIVE_ROWS || r < lr) {
                            const float ai = acc[t][r] * rsc; uint lb, hb; ink2_bound_bits(ai, bnd, norm[r], lb, hb);
                            bestLb[r] = max(bestLb[r], ink2_bf16_to_ord(lb));
                            const uint oa = ink2_float_to_ord(ai); if (oa != 0u) bestPair[r] = max(bestPair[r], (ulong(oa) << 32) | ulong(ri));
                            hi[size_t(r) * N + ri] = ushort(ink2_bf16_to_ord(hb));
                        }
                    }
                }
            }
            for (int r = 0; r < R_CONST; r++) { tgLbOrd[sg * uint(R_CONST) + uint(r)] = bestLb[r]; tgBest[sg * uint(R_CONST) + uint(r)] = bestPair[r]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < lr) {
            uint mxLb = tgLbOrd[tid]; ulong bp = tgBest[tid];
            for (int s = 1; s < BM; s++) { mxLb = max(mxLb, tgLbOrd[s * R_CONST + tid]); bp = max(bp, tgBest[s * R_CONST + tid]); }
            const uint mx = mxLb != 0u ? ink2_float_to_ord(lower[ink2_ord_to_bf16(mxLb)]) : 0u;
            device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
            if (mx > atomic_load_explicit(&tauA[tid], memory_order_relaxed)) atomic_fetch_max_explicit(&tauA[tid], mx, memory_order_relaxed);
            if (bp > reinterpret_cast<const device ulong*>(tauBits + 64)[tid]) atomic_max_explicit(reinterpret_cast<device atomic_ulong*>(tauBits + 64) + tid, bp, memory_order_relaxed);
        }
        """, header: certifiedHeader, mutableInputs: ["tauBits"])

    /// Bounds from a proxy (`V == 1`): all rows (LIST 0) or device list (LIST 1). When
    /// `tauBits_shape[0] == 64` (greedy path), skips `lo` writes, fuses `tau = max(lo)` via
    /// ordered-uint atomic max, and writes dense `hi` for LIST 1 (zero -inf fill).
    private static let proxyKernel = MLXFast.metalKernel(
        name: "inkling2_certified_proxy",
        inputNames: [
            "codes", "scales", "rowScale", "bound", "x", "norm", "lower", "upper", "list", "count",
            "tauBits",
        ],
        outputNames: ["lo", "hi"],
        source: """
        constexpr int TM = (QB == 4 ? 2 : 4), NI = K / 256;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const bool tauMode = tauBits_shape[0] >= 64;
        const bool trackBest = !LIST && tauBits_shape[0] >= 192;
        const uint total = LIST ? count[0] : uint(N);
        const uint stride = LIST ? uint(SIMDGROUPS * TM) : uint(N);
        uint bestOrd = 0u;
        ulong bestPair = 0ull;
        for (uint base = (threadgroup_position_in_grid.x * BM + sg) * TM; base < total; base += stride) {
            uint rs[TM]; float acc[TM];
            #pragma unroll
            for (int t = 0; t < TM; t++) {
                const uint a = min(base + uint(t), total - 1u);
                rs[t] = LIST ? list[a] : a;
                acc[t] = 0.0f;
            }
            for (int i = 0; i < NI; i++) {
                const int k0 = i * 256 + int(lane) * 8;
                const int gIdx = (QB == 4) ? (k0 / 32) : (k0 / 64);
                const int nGrp = (QB == 4) ? (K / 32) : (K / 64);
                float4 xv0, xv1;
                ink2_u4_bf16(*((const device uint4*)(x + k0)), xv0, xv1);
                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    acc[t] = fma(float(scales[size_t(rs[t]) * nGrp + gIdx]), ink2_dot_gemv8<QB, K>(codes, rs[t], i, lane, xv0, xv1), acc[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < TM; t++) acc[t] = simd_sum(acc[t]);
            if (lane == 0u) {
                const float hn = norm[0];
                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    if (base + uint(t) < total) {
                        const uint ri = rs[t];
                        const float ai = (QB == 4) ? (acc[t] * rowScale[ri]) : acc[t];
                        uint lb, hb; ink2_bound_bits(ai, bound[ri], hn, lb, hb);
                        const float lv = lower[lb];
                        if (tauMode) {
                            bestOrd = max(bestOrd, ink2_float_to_ord(lv));
                            if (trackBest) { const uint oa = ink2_float_to_ord(ai); if (oa != 0u) bestPair = max(bestPair, (ulong(oa) << 32) | ulong(ri)); }
                            hi[LIST ? (base + uint(t)) : ri] = upper[hb];
                        } else { lo[ri] = lv; hi[ri] = upper[hb]; }
                    }
                }
            }
        }
        if (tauMode) {
            threadgroup uint tgOrd[BM];
            threadgroup ulong tgBest[BM];
            if (lane == 0u) { tgOrd[sg] = bestOrd; tgBest[sg] = bestPair; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane == 0u) {
                uint mx = tgOrd[0];
                ulong bp = tgBest[0];
                for (int s = 1; s < BM; s++) { mx = max(mx, tgOrd[s]); bp = max(bp, tgBest[s]); }
                device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                if (mx > atomic_load_explicit(&tauA[0], memory_order_relaxed)) {
                    atomic_fetch_max_explicit(&tauA[0], mx, memory_order_relaxed);
                }
                if (trackBest && bp > reinterpret_cast<const device ulong*>(tauBits + 64)[0]) {
                    device atomic_ulong* bestA = reinterpret_cast<device atomic_ulong*>(tauBits + 64);
                    atomic_max_explicit(&bestA[0], bp, memory_order_relaxed);
                }
            }
        }
        """,
        header: certifiedHeader,
        mutableInputs: ["tauBits"])

    /// Appends every row with `hi[r, idx] >= tau[r]` (or `uint(hi16) >= minHb[r]` when `HI16`) for
    /// some live row `r < lr` to `list` (any order). Supports float32/uint32 `tau`, `HI16`, and `HAS_LIVE_ROWS`.
    private static let compactKernel = MLXFast.metalKernel(
        name: "inkling2_certified_compact",
        inputNames: ["hi", "tau", "inList", "inCount", "liveRows"],
        outputNames: ["list", "count"],
        source: """
        const uint totalIn = FROM_LIST ? inCount[0] : uint(N);
        if (threadgroup_position_in_grid.x * 256u >= totalIn) return;
        const uint idx = thread_position_in_grid.x;
        const int R = int(hi_shape[0]), lr = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R) : R;
        bool keep = false;
        if (idx < totalIn) {
            for (int r = 0; r < lr; r++) {
                if constexpr (HI16) {
                    if (uint(hi[size_t(r) * N + idx]) >= tau[r]) { keep = true; break; }
                } else {
                    if (hi[size_t(r) * N + idx] >= ink2_read_tau(tau[r])) { keep = true; break; }
                }
            }
        }
        const uint vote = keep ? 1u : 0u, total = simd_sum(vote);
        if (total > 0u) {
            const uint off = simd_prefix_exclusive_sum(vote);
            uint base = 0u;
            if (thread_index_in_simdgroup == 0u) {
                base = atomic_fetch_add_explicit(&count[0], total, memory_order_relaxed);
            }
            base = simd_broadcast_first(base);
            if (keep) {
                atomic_store_explicit(&list[base + off], FROM_LIST ? inList[idx] : idx, memory_order_relaxed);
            }
        }
        """,
        header: certifiedHeader,
        atomicOutputs: true)

    /// Proxy bounds through 8x8 bfloat MMA tiles with LM16 constant LUT (`33 GPR` on M5M & M3U for
    /// Stage 1, 0 B spill across all R via `RB in {1, 2}` + `tgp.y`).
    private static let proxyTileKernel = MLXFast.metalKernel(
        name: "inkling2_certified_proxy_tile",
        inputNames: [
            "codes", "scales", "rowScale", "bound", "x", "norm", "lower", "upper", "list", "count",
            "liveRows", "tauBits",
        ],
        outputNames: ["lo", "hi"],
        source: """
        constexpr int NSG = LIST ? 1 : 4;
        const int R_raw = int(x_shape[0]), R = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_raw) : R_raw;
        const int mOff = int(threadgroup_position_in_grid.y) * (RB * 8);
        const int mRem = max(0, min(RB * 8, R - mOff));
        if (mRem == 0) return;
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
        const int qid = int(lane) / 4;
        const int fm = (qid & 4) + ((int(lane) / 2) % 4);
        const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
        if constexpr (!LIST) {
            const uint tiles = (uint(N) + 7u) / 8u;
            const uint tile = threadgroup_position_in_grid.x * uint(NSG) + uint(ns);
            const int valid = tile < tiles ? int(min(8u, uint(N) - tile * 8u)) : 0;
            threadgroup float tgMax[TAU_MODE ? NSG * RB * 8 : 1];
            threadgroup ulong tgBest[TAU_MODE ? NSG * RB * 8 : 1];
            if (valid > 0) {
                uint xo[2 * RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    xo[2 * t] = uint(min(mOff + t * 8 + fn, R - 1) * K);
                    xo[2 * t + 1] = uint(min(mOff + t * 8 + fn + 1, R - 1) * K);
                }
                const uint row = tile * 8u + uint(min(fm, valid - 1));
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int grp = 0; grp < K / 64; grp++) {
                    if constexpr (QB == 4) {
                        const uchar2 s2 = ((const device uchar2*)scales)[size_t(row) * (K / 64) + grp];
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                            const float sc = float(half_ ? s2.y : s2.x);
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            ink2_load_unpack_half<4, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                            #pragma unroll
                            for (int t = 0; t < RB; t++) {
                                simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                ink2_mma_b4(pt, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[2 * t] + kx)),
                                    *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                            }
                        }
                    } else {
                        const float sc = float(((const device half*)scales)[size_t(row) * (K / 64) + grp]);
                        simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                            if constexpr (RB == 1) {
                                ink2_mma_b4(part0, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[0] + kx)),
                                    *((const device uint4*)(x + xo[1] + kx)), sh);
                            } else {
                                #pragma unroll
                                for (int t = 0; t < RB; t++) {
                                    simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                    ink2_mma_b4(pt, A0, A1, A2, A3,
                                        *((const device uint4*)(x + xo[2 * t] + kx)),
                                        *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                    acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                    acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                                }
                            }
                        }
                        if constexpr (RB == 1) {
                            acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                            acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                        }
                    }
                }
                const float bnd = (fm < valid) ? bound[row] : 0.0f;
                const float rsc = (QB == 4 && fm < valid) ? rowScale[row] : 1.0f;
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    const int lc0 = t * 8 + fn, lc1 = lc0 + 1, c0 = mOff + lc0, c1 = mOff + lc1;
                    float l0 = -INFINITY, l1 = -INFINITY;
                    uint oa0 = 0u, oa1 = 0u, br0 = row, br1 = row;
                    if (fm < valid && c0 < R) {
                        const float a0 = (QB == 4) ? (acc[t].thread_elements()[0] * rsc) : acc[t].thread_elements()[0];
                        uint lb, hb; ink2_bound_bits(a0, bnd, norm[c0], lb, hb);
                        l0 = lower[lb];
                        if constexpr (!TAU_MODE) lo[size_t(c0) * N + row] = l0;
                        hi[size_t(c0) * N + row] = upper[hb];
                        if constexpr (TAU_MODE) oa0 = ink2_float_to_ord(a0);
                    }
                    if (fm < valid && c1 < R) {
                        const float a1 = (QB == 4) ? (acc[t].thread_elements()[1] * rsc) : acc[t].thread_elements()[1];
                        uint lb, hb; ink2_bound_bits(a1, bnd, norm[c1], lb, hb);
                        l1 = lower[lb];
                        if constexpr (!TAU_MODE) lo[size_t(c1) * N + row] = l1;
                        hi[size_t(c1) * N + row] = upper[hb];
                        if constexpr (TAU_MODE) oa1 = ink2_float_to_ord(a1);
                    }
                    if constexpr (TAU_MODE) {
                        l0 = max(l0, simd_shuffle_xor(l0, 2)); l0 = max(l0, simd_shuffle_xor(l0, 4)); l0 = max(l0, simd_shuffle_xor(l0, 16));
                        l1 = max(l1, simd_shuffle_xor(l1, 2)); l1 = max(l1, simd_shuffle_xor(l1, 4)); l1 = max(l1, simd_shuffle_xor(l1, 16));
                        ink2_reduce_best8(oa0, br0);
                        ink2_reduce_best8(oa1, br1);
                        if (fm == 0) {
                            tgMax[ns * (RB * 8) + lc0] = l0;
                            tgMax[ns * (RB * 8) + lc1] = l1;
                            tgBest[ns * (RB * 8) + lc0] = (oa0 != 0u) ? ((ulong(oa0) << 32) | ulong(br0)) : 0ull;
                            tgBest[ns * (RB * 8) + lc1] = (oa1 != 0u) ? ((ulong(oa1) << 32) | ulong(br1)) : 0ull;
                        }
                    }
                }
            } else if constexpr (TAU_MODE) {
                if (fm == 0) {
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        tgMax[ns * (RB * 8) + t * 8 + fn] = -INFINITY;
                        tgMax[ns * (RB * 8) + t * 8 + fn + 1] = -INFINITY;
                        tgBest[ns * (RB * 8) + t * 8 + fn] = 0ull;
                        tgBest[ns * (RB * 8) + t * 8 + fn + 1] = 0ull;
                    }
                }
            }
            if constexpr (TAU_MODE) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                const bool trackBest = tauBits_shape[0] >= 192;
                device atomic_ulong* bestA = reinterpret_cast<device atomic_ulong*>(tauBits + 64);
                const device ulong* bestCur = reinterpret_cast<const device ulong*>(tauBits + 64);
                for (int lc = int(tid); lc < mRem; lc += int(threads_per_threadgroup.x)) {
                    const int c = mOff + lc;
                    const float mx = max(
                        max(tgMax[lc], tgMax[RB * 8 + lc]),
                        max(tgMax[2 * RB * 8 + lc], tgMax[3 * RB * 8 + lc]));
                    const uint ord = ink2_float_to_ord(mx);
                    if (ord > atomic_load_explicit(&tauA[c], memory_order_relaxed)) {
                        atomic_fetch_max_explicit(&tauA[c], ord, memory_order_relaxed);
                    }
                    if (trackBest) {
                        const ulong bp = max(
                            max(tgBest[lc], tgBest[RB * 8 + lc]),
                            max(tgBest[2 * RB * 8 + lc], tgBest[3 * RB * 8 + lc]));
                        if (bp > bestCur[c]) {
                            atomic_max_explicit(&bestA[c], bp, memory_order_relaxed);
                        }
                    }
                }
            }
            return;
        }
        const uint total = count[0], tiles = (total + 7u) / 8u;
        if (threadgroup_position_in_grid.x >= tiles) return;
        threadgroup float buf[SK * RB * 64];
        threadgroup float* mine = buf + ks * RB * 64;
        threadgroup atomic_uint tgTau[TAU_MODE ? RB * 8 : 1];
        if constexpr (TAU_MODE) {
            for (int lc = int(tid); lc < mRem; lc += int(threads_per_threadgroup.x)) {
                atomic_store_explicit(&tgTau[lc], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint xo[2 * RB];
        #pragma unroll
        for (int t = 0; t < RB; t++) {
            xo[2 * t] = uint(min(mOff + t * 8 + fn, R - 1) * K);
            xo[2 * t + 1] = uint(min(mOff + t * 8 + fn + 1, R - 1) * K);
        }
        for (uint tile = threadgroup_position_in_grid.x; tile < tiles; tile += uint(TILEGROUPS)) {
            const int valid = int(min(8u, total - tile * 8u));
            const uint at_row = tile * 8u + uint(min(fm, valid - 1));
            const uint row = list[at_row];
            simdgroup_float8x8 acc[RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int grp = ks; grp < K / 64; grp += SK) {
                if constexpr (QB == 4) {
                    const uchar2 s2 = ((const device uchar2*)scales)[size_t(row) * (K / 64) + grp];
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        const float sc = float(half_ ? s2.y : s2.x);
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_load_unpack_half<4, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                        #pragma unroll
                        for (int t = 0; t < RB; t++) {
                            simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            ink2_mma_b4(pt, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[2 * t] + kx)),
                                *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                            acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                            acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                        }
                    }
                } else {
                    const float sc = float(((const device half*)scales)[size_t(row) * (K / 64) + grp]);
                    simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                        if constexpr (RB == 1) {
                            ink2_mma_b4(part0, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[0] + kx)),
                                *((const device uint4*)(x + xo[1] + kx)), sh);
                        } else {
                            #pragma unroll
                            for (int t = 0; t < RB; t++) {
                                simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                ink2_mma_b4(pt, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[2 * t] + kx)),
                                    *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                            }
                        }
                    }
                    if constexpr (RB == 1) {
                        acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                        acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < RB; t++) simdgroup_store(acc[t], mine + t * 64, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int cols = RB * 8;
            for (int e = int(tid); e < cols * 8; e += int(threads_per_threadgroup.x)) {
                const int nl = e % 8, lc = e / 8, c = mOff + lc;
                float lv = -INFINITY;
                if (c < R && nl < valid) {
                    const int at = ((lc / 8) * 8 + nl) * 8 + (lc % 8);
                    float a = buf[at];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) a += buf[s * RB * 64 + at];
                    const uint pos = tile * 8u + uint(nl), orow = list[pos];
                    if constexpr (QB == 4) a *= rowScale[orow];
                    uint lb, hb; ink2_bound_bits(a, bound[orow], norm[c], lb, hb);
                    lv = lower[lb];
                    if constexpr (!TAU_MODE) lo[size_t(c) * N + orow] = lv;
                    hi[size_t(c) * N + (TAU_MODE ? pos : orow)] = upper[hb];
                }
                if constexpr (TAU_MODE) {
                    lv = max(lv, simd_shuffle_xor(lv, 1)); lv = max(lv, simd_shuffle_xor(lv, 2)); lv = max(lv, simd_shuffle_xor(lv, 4));
                    if (nl == 0 && lc < mRem) {
                        atomic_fetch_max_explicit(&tgTau[lc], ink2_float_to_ord(lv), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (TAU_MODE) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
            for (int lc = int(tid); lc < mRem; lc += int(threads_per_threadgroup.x)) {
                const uint ord = atomic_load_explicit(&tgTau[lc], memory_order_relaxed);
                if (ord > atomic_load_explicit(&tauA[mOff + lc], memory_order_relaxed)) {
                    atomic_fetch_max_explicit(&tauA[mOff + lc], ord, memory_order_relaxed);
                }
            }
        }
        """,
        header: certifiedHeader,
        mutableInputs: ["tauBits"])

    /// Exact `τ` tightening (1 TG/row): evaluates `softcap(rowProduct(h[r], w[j*]))` bit-equally
    /// and computes exact `minHbOut[r]` threshold on `upper` for `ushort` Stage-1 `compactKernel`.
    private static let exactTauKernel = MLXFast.metalKernel(
        name: "inkling2_certified_exact_tau",
        inputNames: ["x", "w", "norm", "table", "upper", "tauBits", "dep", "liveRows"],
        outputNames: ["tauOut", "minHbOut"],
        source: """
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const int R = int(x_shape[0]), ks = int(simdgroup_index_in_threadgroup);
        if (r == 0u) for (uint c = tid; c < 64u; c += threads_per_threadgroup.x) if (c >= uint(R)) { tauOut[c] = 0u; minHbOut[c] = 0x10000u; }
        if constexpr (HAS_LIVE_ROWS) { if (int(r) >= max(liveRows[0], 1)) { if (tid == 0u) { tauOut[r] = 0u; minHbOut[r] = 0x10000u; } return; } }
        uint baseOrd = tauBits[r] | ink2_dep_zero(dep[0]);
        const uint jstar = tauBits[64u + 2u * r], ordA = tauBits[64u + 2u * r + 1u];
        if (!isfinite(norm[r]) || ordA == 0u || jstar >= uint(N)) {
            if (tid == 0u) {
                tauOut[r] = baseOrd;
                const float tau = ink2_read_tau(baseOrd);
                uint lo_o = 0x007Fu, hi_o = 0xFF81u;
                while (lo_o < hi_o) { const uint mid = (lo_o + hi_o) >> 1; if (upper[ink2_ord_to_bf16(mid)] >= tau) hi_o = mid; else lo_o = mid + 1u; }
                minHbOut[r] = lo_o;
            }
            return;
        }
        threadgroup float buf[SK * 64]; threadgroup float* mine = buf + ks * 64;
        const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint sh = uint(fm & 1) * 16u;
        const device T* wrow = w + size_t(jstar) * K; const device T* xrow = x + size_t(r) * K;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int s = ks; s < K / 32; s += SK) {
            const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
            A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
            A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
            A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
            A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
            const uint4 u = *((const device uint4*)(xrow + s * 32 + (fm / 2) * 8));
            ink2_mma_b4(acc, A0, A1, A2, A3, u, u, sh);
        }
        simdgroup_store(acc, mine, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float v = buf[0];
            #pragma unroll
            for (int s = 1; s < SK; s++) v += buf[s * 64];
            const float f = table[as_type<ushort>(static_cast<T>(v))];
            if (!isnan(f)) baseOrd = max(baseOrd, ink2_float_to_ord(f));
            tauOut[r] = baseOrd;
            const float tau = ink2_read_tau(baseOrd);
            uint lo_o = 0x007Fu, hi_o = 0xFF81u;
            while (lo_o < hi_o) { const uint mid = (lo_o + hi_o) >> 1; if (upper[ink2_ord_to_bf16(mid)] >= tau) hi_o = mid; else lo_o = mid + 1u; }
            minHbOut[r] = lo_o;
        }
        """,
        header: certifiedHeader)

    /// Exact logits of the listed rows: `rowProduct`'s bfloat MMA tile with rows read through the
    /// list (`ink2_mma_tile` with `OPT = bfloat`), split-K partials added in index order, rounded
    /// to T. Writes `[c, row]`.
    private static let exactKernel = MLXFast.metalKernel(
        name: "inkling2_certified_exact",
        inputNames: ["x", "w", "list", "count", "liveRows"],
        outputNames: ["out"],
        source: """
            const int R_raw = int(x_shape[0]), R = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_raw) : R_raw;
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int ks = sg % SK;
            threadgroup float buf[SK * RB * 64];
            threadgroup float* mine = buf + ks * RB * 64;
            const uint total = count[0];
            const uint tiles = (total + 7u) / 8u;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            uint xo[2 * RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
                xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
            }
            for (uint tile = threadgroup_position_in_grid.x; tile < tiles; tile += TILEGROUPS) {
                const int valid = int(min(8u, total - tile * 8u));
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                const int wr = min(fm, valid - 1);
                const device T* wrow = w + size_t(list[tile * 8u + uint(wr)]) * K;
                for (int s = ks; s < K / 32; s += SK) {
                    const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    A0.thread_elements()[0] = as_type<T>(ushort(aw.x));
                    A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                    A1.thread_elements()[0] = as_type<T>(ushort(aw.y));
                    A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                    A2.thread_elements()[0] = as_type<T>(ushort(aw.z));
                    A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                    A3.thread_elements()[0] = as_type<T>(ushort(aw.w));
                    A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                    const int kx = s * 32 + (fm / 2) * 8;
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        const uint4 u = *((const device uint4*)(x + xo[2 * t] + kx));
                        const uint4 v = *((const device uint4*)(x + xo[2 * t + 1] + kx));
                        simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
                        B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh));
                        B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
                        B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh));
                        B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
                        B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh));
                        B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
                        B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh));
                        B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
                        simdgroup_multiply_accumulate(acc[t], A0, B0, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A1, B1, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A2, B2, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A3, B3, acc[t]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    simdgroup_store(acc[t], mine + t * 64, 8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cols = RB * 8;
                for (int e = int(thread_index_in_threadgroup); e < cols * 8;
                     e += int(threads_per_threadgroup.x)) {
                    const int nl = e % 8;
                    const int c = (e / 8) % cols;
                    if (c >= R || nl >= valid) {
                        continue;
                    }
                    const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                    float value = buf[at];
                    for (int s = 1; s < SK; s++) {
                        value += buf[s * RB * 64 + at];
                    }
                    out[size_t(c) * N + list[tile * 8u + uint(nl)]] = static_cast<T>(value);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """,
        header: "#include <metal_simdgroup_matrix>\n")

    /// Single-pass LM16 int4/int8 DSpark base unembed (`V = 1...4`, coalesced `TM = 4, BM = 4` FP16 LUT, 0 B spill).
    private static let dsparkBaseGemvKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_base_gemv", inputNames: ["codes", "scales", "rowScale", "x", "list"], outputNames: ["out"],
        source: """
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, base = (threadgroup_position_in_grid.x * uint(BM) + sg) * uint(TM);
        if (base >= uint(N)) return;
        float acc[TM][R_CONST];
        #pragma unroll
        for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = 0.0f;
        if constexpr (QB == 4 && !LISTED) {
            ink2_lm16_kloop<R_CONST, TM, K, N>(codes, scales, x, base, lane, acc);
            #pragma unroll
            for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = simd_sum(acc[t][r]);
            if (lane == 0u) for (int t = 0; t < TM; t++) if (base + uint(t) < uint(N)) {
                const uint ri = base + uint(t); const float rsc = rowScale[ri];
                for (int r = 0; r < R_CONST; r++) out[size_t(r) * N + ri] = static_cast<bfloat16_t>(acc[t][r] * rsc);
            }
        } else {
            uint rs[TM]; for (int t = 0; t < TM; t++) { const uint a = min(base + uint(t), uint(N - 1)); rs[t] = LISTED ? list[a] : a; }
            const device uint4* x4 = (const device uint4*)x;
            for (int i = 0; i < K / 256; i++) {
                const int k0 = i * 256 + int(lane) * 8, gIdx = (QB == 4) ? (k0 / 32) : (k0 / 64), nGrp = (QB == 4) ? (K / 32) : (K / 64);
                float sc[TM]; for (int t = 0; t < TM; t++) sc[t] = float(scales[size_t(rs[t]) * nGrp + gIdx]);
                for (int r = 0; r < R_CONST; r++) {
                    float4 xv0, xv1; ink2_u4_bf16(x4[size_t(r) * (K / 8) + i * 32 + int(lane)], xv0, xv1);
                    for (int t = 0; t < TM; t++) acc[t][r] = fma(sc[t], ink2_dot_gemv8<QB, K>(codes, rs[t], i, lane, xv0, xv1), acc[t][r]);
                }
            }
            for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = simd_sum(acc[t][r]);
            if (lane == 0u) for (int t = 0; t < TM; t++) if (base + uint(t) < uint(N)) {
                const float rsc = (QB == 4) ? rowScale[rs[t]] : 1.0f;
                for (int r = 0; r < R_CONST; r++) out[size_t(r) * N + base + uint(t)] = static_cast<bfloat16_t>(acc[t][r] * rsc);
            }
        }
        """, header: certifiedHeader)

    /// Single-pass LM16 int4 / int8 approximate unembedding for DSpark drafter (`V = 2...64`, bfloat MMA).
    /// `SK = 1, NSG = 4`, `RB in {1, 2}` + `tgp.y` (`<= 48 GPR / 0 B spill` on M5M & M3U), zero TG mem.
    private static let dsparkBaseTileKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_base",
        inputNames: ["codes", "scales", "rowScale", "x", "list"],
        outputNames: ["out"],
        source: """
        constexpr int NSG = 4;
        const int R = int(x_shape[0]), mOff = int(threadgroup_position_in_grid.y) * (RB * 8);
        const uint lane = thread_index_in_simdgroup, ns = simdgroup_index_in_threadgroup;
        const uint tiles = (uint(N) + 7u) / 8u, tile = threadgroup_position_in_grid.x * uint(NSG) + ns;
        if (tile >= tiles) return;
        const int valid = int(min(8u, uint(N) - tile * 8u));
        const int qid = int(lane) / 4;
        const int fm = (qid & 4) + ((int(lane) / 2) % 4);
        const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
        const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
        uint xo[2 * RB];
        #pragma unroll
        for (int t = 0; t < RB; t++) {
            xo[2 * t] = uint(min(mOff + t * 8 + fn, R - 1) * K);
            xo[2 * t + 1] = uint(min(mOff + t * 8 + fn + 1, R - 1) * K);
        }
        const uint pos = tile * 8u + uint(min(fm, valid - 1));
        const uint row = LISTED ? list[pos] : pos;
        simdgroup_float8x8 acc[RB];
        #pragma unroll
        for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int grp = 0; grp < K / 64; grp++) {
            if constexpr (QB == 4) {
                const uchar2 s2 = ((const device uchar2*)scales)[size_t(row) * (K / 64) + grp];
                #pragma unroll
                for (int half_ = 0; half_ < 2; half_++) {
                    const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                    const float sc = float(half_ ? s2.y : s2.x);
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    ink2_load_unpack_half<4, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        ink2_mma_b4(pt, A0, A1, A2, A3,
                            *((const device uint4*)(x + xo[2 * t] + kx)),
                            *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                        acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                        acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                    }
                }
            } else {
                const float sc = float(((const device half*)scales)[size_t(row) * (K / 64) + grp]);
                simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (int half_ = 0; half_ < 2; half_++) {
                    const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                    if constexpr (RB == 1) {
                        ink2_mma_b4(part0, A0, A1, A2, A3,
                            *((const device uint4*)(x + xo[0] + kx)),
                            *((const device uint4*)(x + xo[1] + kx)), sh);
                    } else {
                        #pragma unroll
                        for (int t = 0; t < RB; t++) {
                            simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            ink2_mma_b4(pt, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[2 * t] + kx)),
                                *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                            acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                            acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                        }
                    }
                }
                if constexpr (RB == 1) {
                    acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                    acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                }
            }
        }
        if (fm < valid) {
            const uint outPos = tile * 8u + uint(fm);
            const float rsc = (QB == 4) ? rowScale[row] : 1.0f;
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                const int c0 = mOff + t * 8 + fn;
                if (c0 < R) out[size_t(c0) * N + outPos] = static_cast<T>((QB == 4) ? (acc[t].thread_elements()[0] * rsc) : acc[t].thread_elements()[0]);
                if (c0 + 1 < R) out[size_t(c0 + 1) * N + outPos] = static_cast<T>((QB == 4) ? (acc[t].thread_elements()[1] * rsc) : acc[t].thread_elements()[1]);
            }
        }
        """,
        header: certifiedHeader)

    /// Per row r over the listed rows: 1-barrier simdgroup reduction (96 B TG, 15 GPR, 0 B spill).
    private static let selectKernel = MLXFast.metalKernel(
        name: "inkling2_certified_select", inputNames: ["logits", "table", "list", "count", "liveRows"], outputNames: ["token", "flag"],
        source: """
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, total = count[0];
        if constexpr (HAS_LIVE_ROWS) { if (int(r) >= max(liveRows[0], 1)) { if (tid == 0u) { token[r] = 0; flag[r] = 0; } return; } }
        float best = -INFINITY; uint index = 0xFFFFFFFFu, firstNaN = 0xFFFFFFFFu;
        for (uint i = tid; i < total; i += THREADS) {
            const uint j = list[i]; const float f = table[as_type<ushort>(logits[size_t(r) * N + j])];
            if (isnan(f)) firstNaN = min(firstNaN, j); else if (f > best || (f == best && j < index)) { best = f; index = j; }
        }
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ob = simd_shuffle_xor(best, d); const uint oi = simd_shuffle_xor(index, d);
            if (ob > best || (ob == best && oi < index)) { best = ob; index = oi; }
            firstNaN = min(firstNaN, simd_shuffle_xor(firstNaN, d));
        }
        threadgroup float sb[8]; threadgroup uint si[8], sn[8];
        if (lane == 0u) { sb[sg] = best; si[sg] = index; sn[sg] = firstNaN; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float b = lane < 8u ? sb[lane] : -INFINITY; uint ix = lane < 8u ? si[lane] : 0xFFFFFFFFu, nn = lane < 8u ? sn[lane] : 0xFFFFFFFFu;
            for (ushort d = 4; d > 0; d >>= 1) {
                const float ob = simd_shuffle_xor(b, d); const uint oi = simd_shuffle_xor(ix, d);
                if (ob > b || (ob == b && oi < ix)) { b = ob; ix = oi; }
                nn = min(nn, simd_shuffle_xor(nn, d));
            }
            if (lane == 0u) { const bool bad = nn != 0xFFFFFFFFu; token[r] = int(bad ? nn : ix); flag[r] = bad ? 1 : 0; }
        }
        """)

    // MARK: Launches

    /// Research and tests: when true, every launch records the MLX library it needs in
    /// `censusVariants`, keyed the way MLX names a custom kernel library (kernel, template
    /// arguments, each input's dtype and whether it is small enough for the constant address
    /// space, output dtypes). Row counts are runtime values in every kernel, so the set is fixed
    /// for a head: RB (1, 2, 4, 8), QB (6, 8), LIST, the exact stage's two tile-group counts, and
    /// R-sized inputs below or from 8 elements.
    public static var censusEnabled: Bool {
        get { censusLock.withLock { censusOn } }
        set { censusLock.withLock { censusOn = newValue } }
    }
    private static let censusLock = NSLock()
    // Both guarded by `censusLock`: engines on one model launch from several threads while a
    // test may switch the census on or off.
    nonisolated(unsafe) private static var censusOn = false
    nonisolated(unsafe) private static var census = Set<String>()
    public static var censusVariants: Set<String> { censusLock.withLock { census } }

    private static func launch(
        _ kernel: MLXFast.MLXFastKernel, _ name: String, _ inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)], grid: (Int, Int, Int),
        threadGroup: (Int, Int, Int), outputShapes: [[Int]], outputDTypes: [DType],
        initValue: Float? = nil
    ) -> [MLXArray] {
        if censusEnabled {
            var key = name
            for (k, v) in template { key += "_\(k)=\(v)" }
            for a in inputs { key += "_\(a.dtype)" + (a.ndim == 0 ? "s" : a.size < 8 ? "c" : "") }
            for d in outputDTypes { key += "_\(d)" }
            censusLock.withLock { _ = census.insert(key) }
        }
        return kernel(
            inputs, template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: outputShapes, outputDTypes: outputDTypes, initValue: initValue)
    }

    /// Compiles every kernel variant this head can use for 1 ... `maxRows` rows (1 <= maxRows <=
    /// 64), greedy, temperature-only and through the public primitives, so no later call of any
    /// row count builds a library mid-request: row counts 1 (one-row proxy), 2 and 8 (R-sized
    /// inputs in constant and device memory), 9, 17 and 33 (the tile widths RB 2, 4, 8).
    private struct LaunchKey: Hashable { let kind, a, b, c, d: Int }
    private final class LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count > 1024 { cache.removeAll() }
                let built = make(); cache[key] = built; return built
            }
        }
    }
    private static let launchCache = LaunchCache()
    nonisolated(unsafe) private static let emptyU32: MLXArray = { let a = MLXArray([UInt32(0)]); eval(a); return a }()
    nonisolated(unsafe) private static let emptyI32: MLXArray = { let a = MLXArray([Int32(64)]); eval(a); return a }()

    /// Optional `[1]` int32 device scalar (`1 ... R`) bounding live rows for the current forward;
    /// rows `r >= liveRows[0]` are dynamically skipped across certified Stage 1/2/3 kernels.
    @TaskLocal public static var currentLiveRows: CBv2MTPVerificationRowLimit.Value?

    public func warm(maxRows: Int = 64) {
        precondition((1 ... 64).contains(maxRows), "warm-up covers 1 ... 64 rows")
        for r in [1, 2, 3, 4, 8, 9, 17, 33] where r <= maxRows {
            let hidden = MLXRandom.normal([r, columns], key: MLXRandom.key(UInt64(r)))
                .asType(.bfloat16)
            let u = MLXRandom.uniform(
                low: Float(0), high: Float(1), [r, rows], key: MLXRandom.key(UInt64(100 + r)))
            let noise = SamplerV2.exponentialNoise(fromUniform: u)
            let greedyRows = (0 ..< r).map { $0 % 2 == 1 }
            let g = greedy(hidden)
            if (r == 3 || r == 4), Inkling2RowSkip.enabled {
                let gLR = greedy(hidden, liveRows: Inkling2RowSkip.unlimited)
                eval(gLR.tokens, gLR.nonFinite)
            }
            let race = select(
                hidden, greedy: greedyRows,
                temperature: MLXArray.full([r, 1], values: MLXArray(Float(0.8))), noise: noise)
            // The two proxy / list combinations `select` does not use.
            let all = MLXArray(Array(UInt32(0) ..< UInt32(rows)))
            let n = MLXArray([UInt32(rows)])
            let b8 = proxyBounds(hidden, proxy: .int8)
            let b6 = proxyBounds(hidden, proxy: .int6, rows: (all, n))
            eval(g.tokens, g.nonFinite, race.tokens, race.nonFinite, b8.lower, b6.upper)
        }
    }

    // MARK: Selection

    /// `hidden`: `[R, K]` bf16 final-norm rows (1 <= R <= 64). Greedy tokens of the full product.
    /// Optional `liveRows`: `[1]` int32 device scalar (`1 ... R`); rows `r >= liveRows[0]` are
    /// dynamically skipped (returning `0`) with zero impact on certified exactness of `r < liveRows[0]`.
    public func greedy(_ hidden: MLXArray, liveRows: MLXArray? = nil) -> Selection {
        greedyDetailed(hidden, liveRows: liveRows).selection
    }

    /// `greedy` plus the exact-stage logits `[R, N]` (valid at the listed rows) and that list.
    func greedyDetailed(_ hidden: MLXArray, liveRows: MLXArray? = nil) -> (
        selection: Selection, exact: MLXArray, list: MLXArray, count: MLXArray
    ) {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)),
            "certified head needs bf16 [1...64, K]")
        let lr = (hidden.dim(0) > 1 && !Self.censusEnabled) ? liveRows : nil
        let norm = Self.upperNorm(hidden, liveRows: lr), empty = Self.emptyU32
        let tauBits = MLXArray([UInt32](repeating: 0, count: 192), [192])
        // Stage 1: LM16-g32 int4 bounds + proxy argmax j* -> 1-row exact MMA tau tightening.
        let hi4 = boundsTau(
            codes4, scales4, rowScale4, bound4, bits: 4, hidden, norm, list: empty, count: empty,
            listed: false, tauBits: tauBits, liveRows: lr)
        let (tau1, minHb1) = exactTau(hidden, norm: norm, tauBits: tauBits, dep: hi4, liveRows: lr)
        let (list1, count1) = compact(
            hi4, hi4.dtype == .uint16 ? minHb1 : tau1, inList: empty, inCount: empty,
            fromList: false, liveRows: lr)
        // Stage 2: int8 bounds over stage-1 survivors (dense hi8, in-place tau1).
        let hi8 = boundsTau(
            codes8, scales8, rowScale4, bound8, bits: 8, hidden, norm, list: list1, count: count1,
            listed: true, tauBits: tau1, liveRows: lr)
        let (list2, count2) = compact(
            hi8, tau1, inList: list1, inCount: count1, fromList: true, liveRows: lr)
        // Stage 3: exact logits of remaining rows; first maximum.
        let exact = exactLogits(hidden, list: list2, count: count2, liveRows: lr)
        let picked = firstMaximum(exact, list: list2, count: count2, liveRows: lr)
        let selection = Selection(
            tokens: picked.tokens, nonFinite: picked.flags,
            candidateCounts: concatenated([count1, count2], axis: 0))
        return (selection, exact, list2, count2)
    }

    private func exactTau(
        _ hidden: MLXArray, norm: MLXArray, tauBits: MLXArray, dep: MLXArray,
        liveRows: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        let r = hidden.dim(0), sk = Inkling2Kernels.splitK(columns), threads = 32 * sk
        let hasLR = liveRows != nil, isU16 = dep.dtype == .uint16
        let out = Self.launchCache.launch(
            LaunchKey(kind: 4, a: r, b: columns, c: rows, d: (sk << 2) | (hasLR ? 2 : 0) | (isU16 ? 1 : 0))
        ) {
            Self.exactTauKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", columns), ("N", rows), ("SK", sk),
                    ("HAS_LIVE_ROWS", hasLR),
                ],
                grid: (r * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[64], [64]], outputDTypes: [.uint32, .uint32])
        }([hidden, weight, norm, softcapTable, upperEnvelope, tauBits, dep, liveRows ?? Self.emptyI32])
        return (out[0], out[1])
    }

    /// Exact bf16 logits `[R, N]` of the listed rows (other entries are not written).
    private func exactLogits(
        _ hidden: MLXArray, list: MLXArray, count: MLXArray,
        tileGroups: Int = Inkling2CertifiedHead.exactThreadgroups, liveRows: MLXArray? = nil
    ) -> MLXArray {
        let r = hidden.dim(0)
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let sk = Inkling2Kernels.splitK(columns)
        return Self.launch(
            Self.exactKernel, "exactKernel",
            [hidden, weight, list, count, liveRows ?? Self.emptyI32],
            template: [
                ("T", DType.bfloat16), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("TILEGROUPS", tileGroups), ("HAS_LIVE_ROWS", liveRows != nil),
            ],
            grid: (tileGroups * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
            outputShapes: [[r, rows]], outputDTypes: [.bfloat16])[0]
    }

    /// Per row: the first maximum of the softcapped listed logits and the non-finite flag.
    private func firstMaximum(
        _ exact: MLXArray, list: MLXArray, count: MLXArray, liveRows: MLXArray? = nil
    ) -> (tokens: MLXArray, flags: MLXArray) {
        let r = exact.dim(0)
        let out = Self.launch(
            Self.selectKernel, "selectKernel",
            [exact, softcapTable, list, count, liveRows ?? Self.emptyI32],
            template: [("N", rows), ("THREADS", 256), ("HAS_LIVE_ROWS", liveRows != nil)],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r]], outputDTypes: [.int32, .int32])
        return (out[0], out[1])
    }

    /// `‖h‖₂` per row, scaled against overflow and rounded up generously; +inf when a row is
    /// non-finite or larger than 1e30 in magnitude (then every vocabulary row is a candidate).
    static func upperNorm(_ hidden: MLXArray, liveRows: MLXArray? = nil) -> MLXArray {
        if hidden.ndim == 2, hidden.dtype == .bfloat16, hidden.dim(1) % 8 == 0, hidden.dim(0) > 0 {
            let r = hidden.dim(0), k = hidden.dim(1), hasLR = liveRows != nil
            return Self.launchCache.launch(LaunchKey(kind: 1, a: r, b: k, c: hasLR ? 1 : 0, d: 0)) {
                Self.upperNormKernel.prepare(
                    template: [("K", k), ("HAS_LIVE_ROWS", hasLR)],
                    grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[r]], outputDTypes: [.float32])
            }([hidden, liveRows ?? Self.emptyI32])[0]
        }
        let h = hidden.asType(.float32)
        let peak = abs(h).max(axis: -1)
        let scale = which(peak .> 0, peak, MLXArray(Float(1)))
        let norm =
            scale * sqrt(sum(square(h / scale.expandedDimensions(axis: -1)), axis: -1))
            * Float(1.001)
        let bad = logicalOr(logicalOr(isNaN(norm), isInf(norm)), peak .> Float(1e30))
        return which(bad, MLXArray(Float.infinity), norm)
    }

    /// Greedy proxy pass: skips `lo` DRAM writes, fuses `tau = max(lo)` into `tauBits` (size 64),
    /// and writes dense `hi` for Stage 2 (`listed == true`, zero `-inf` fill).
    private func boundsTau(
        _ codes: MLXArray, _ scales: MLXArray, _ rowScale: MLXArray, _ bound: MLXArray, bits: Int,
        _ x: MLXArray, _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool,
        tauBits: MLXArray, liveRows: MLXArray? = nil
    ) -> MLXArray {
        let r = x.dim(0)
        if bits == 4 && !listed && (1 ... 4).contains(r) && tauBits.dim(0) >= 192 && !Self.censusEnabled {
            let bm = 4, tm = 4, groups = (rows + tm * bm - 1) / (tm * bm), threads = 32 * bm
            let hasLR = liveRows != nil && r > 1
            return Self.launchCache.launch(
                LaunchKey(kind: 2, a: r, b: columns, c: rows, d: (bm << 1) | (hasLR ? 1 : 0))
            ) {
                Self.proxyGemvMultiKernel.prepare(
                    template: [
                        ("R_CONST", r), ("K", columns), ("N", rows), ("TM", tm), ("BM", bm),
                        ("HAS_LIVE_ROWS", hasLR),
                    ],
                    grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[r, rows]], outputDTypes: [.uint16])
            }([codes, scales, rowScale, bound, x, norm, lowerEnvelope, liveRows ?? Self.emptyI32, tauBits])[0]
        }
        if r == 1 {
            return gemvBounds(
                codes, scales, rowScale, bound, bits: bits, x, norm, list: list, count: count,
                listed: listed, lower: lowerEnvelope, upper: upperEnvelope, tauBits: tauBits).1
        }
        let rb = r <= 8 ? 1 : 2
        let mTiles = r <= 8 ? 1 : (r + 15) / 16
        let sk = listed ? 4 : 1
        let nsg = listed ? 1 : 4
        let groups = listed ? Self.listTileGroups : (rows + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * sk * nsg
        return Self.launch(
            Self.proxyTileKernel, "proxyTileKernel",
            [codes, scales, rowScale, bound, x, norm, lowerEnvelope, upperEnvelope, list, count, liveRows ?? Self.emptyI32, tauBits],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("LIST", listed), ("TAU_MODE", true),
                ("TILEGROUPS", Self.listTileGroups), ("HAS_LIVE_ROWS", liveRows != nil),
            ],
            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1], [r, rows]], outputDTypes: [.float32, .float32])[1]
    }

    /// One row: the gemv-style proxy kernel. Two to 64 rows: the MMA tile kernel, which reads each
    /// proxy row once for all of them.
    private func bounds(
        _ codes: MLXArray, _ scales: MLXArray, _ rowScale: MLXArray, _ bound: MLXArray, bits: Int,
        _ x: MLXArray, _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool,
        envelope: Envelope? = nil
    ) -> (MLXArray, MLXArray) {
        let r = x.dim(0)
        let lowerEnvelope = envelope?.lower ?? self.lowerEnvelope
        let upperEnvelope = envelope?.upper ?? self.upperEnvelope
        let dummyTau = MLXArray([UInt32](repeating: 0, count: 8), [8])
        if r == 1 {
            return gemvBounds(
                codes, scales, rowScale, bound, bits: bits, x, norm, list: list, count: count,
                listed: listed, lower: lowerEnvelope, upper: upperEnvelope, tauBits: dummyTau)
        }
        let rb = r <= 8 ? 1 : 2
        let mTiles = r <= 8 ? 1 : (r + 15) / 16
        let sk = listed ? 4 : 1
        let nsg = listed ? 1 : 4
        let groups = listed ? Self.listTileGroups : (rows + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * sk * nsg
        let out = Self.launch(
            Self.proxyTileKernel, "proxyTileKernel",
            [codes, scales, rowScale, bound, x, norm, lowerEnvelope, upperEnvelope, list, count, Self.emptyI32, dummyTau],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("LIST", listed), ("TAU_MODE", false),
                ("TILEGROUPS", Self.listTileGroups), ("HAS_LIVE_ROWS", false),
            ],
            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[r, rows], [r, rows]], outputDTypes: [.float32, .float32],
            initValue: listed ? -Float.infinity : nil)
        return (out[0], out[1])
    }

    private func gemvBounds(
        _ codes: MLXArray, _ scales: MLXArray, _ rowScale: MLXArray, _ bound: MLXArray, bits: Int,
        _ x: MLXArray, _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool,
        lower: MLXArray, upper: MLXArray, tauBits: MLXArray
    ) -> (MLXArray, MLXArray) {
        let tauMode = tauBits.dim(0) >= 64
        let bm = 4, tm = bits == 4 ? 2 : 4
        let groups =
            listed ? Self.listSimdgroups / bm : (rows + tm * bm - 1) / (tm * bm)
        let out = Self.launch(
            Self.proxyKernel, "proxyKernel",
            [codes, scales, rowScale, bound, x, norm, lower, upper, list, count, tauBits],
            template: [
                ("QB", bits), ("V", x.dim(0)), ("K", columns), ("N", rows), ("BM", bm),
                ("LIST", listed), ("SIMDGROUPS", Self.listSimdgroups),
            ],
            grid: (groups * 32, bm, 1), threadGroup: (32, bm, 1),
            outputShapes: [tauMode ? [1] : [x.dim(0), rows], [x.dim(0), rows]],
            outputDTypes: [.float32, .float32],
            initValue: (listed && !tauMode) ? -Float.infinity : nil)
        return (out[0], out[1])
    }

    private func compact(
        _ hi: MLXArray, _ tau: MLXArray, inList: MLXArray? = nil, inCount: MLXArray? = nil,
        fromList: Bool = false, liveRows: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        let empty = Self.emptyU32, isHi16 = hi.dtype == .uint16, hasLR = liveRows != nil
        let out = Self.launch(
            Self.compactKernel, "compactKernel",
            [hi, tau, inList ?? empty, inCount ?? empty, liveRows ?? Self.emptyI32],
            template: [("N", rows), ("FROM_LIST", fromList), ("HI16", isHi16), ("HAS_LIVE_ROWS", hasLR)],
            grid: ((rows + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows], [1]], outputDTypes: [.uint32, .uint32], initValue: 0)
        return (out[0], out[1])
    }

    /// Tests only: every temperature-only row takes the full-vocabulary fallback
    /// (`DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK=1`).
    static let forceRaceFallback: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK"] == "1"

    /// Score bounds `F / T - ln(noise)` from F bounds, widened for the float error of this
    /// arithmetic and of the engine's own `F / T` (an upper bound of -inf stays -inf).
    private static let scoreKernel = MLXFast.metalKernel(
        name: "inkling2_certified_scores",
        inputNames: ["lo", "hi", "divisor", "noise"],
        outputNames: ["slo", "shi"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint r = i / uint(N);
            const float t = divisor[r];
            const float ln = log(noise[i]);
            const float a = lo[i] / t;
            const float b = hi[i] / t;
            slo[i] = (a - ln) - (fabs(a) + fabs(ln)) * 1e-5f - 1e-6f;
            shi[i] = hi[i] == -INFINITY
                ? -INFINITY : (b - ln) + (fabs(b) + fabs(ln)) * 1e-5f + 1e-6f;
            """)

    /// Threadgroups per row in the race certification's first pass.
    static let raceGroups = 32

    /// Race certification, first pass (`raceGroups` threadgroups of 256 per row): over its share of
    /// the vocabulary, each threadgroup keeps the best exact candidate score `F / T - ln(noise)`
    /// (first index on ties), the runner-up among candidates, the largest upper bound of every
    /// other row and whether any of those was NaN.
    private static let racePartialKernel = MLXFast.metalKernel(
        name: "inkling2_certified_race_partial",
        inputNames: ["logits", "table", "mask", "noise", "divisor", "shi1", "shi2", "hi8"],
        outputNames: ["pb1", "pi1", "pb2", "pout", "pbad"],
        source: """
            const uint tg = threadgroup_position_in_grid.x;
            const uint r = tg / uint(G);
            const uint g = tg % uint(G);
            const uint tid = thread_index_in_threadgroup;
            const float t = divisor[r];
            float b1 = -INFINITY;
            uint i1 = 0xFFFFFFFFu;
            float b2 = -INFINITY;
            float out = -INFINITY;
            uint bad = 0u;
            for (uint j = g * 256u + tid; j < uint(N); j += uint(G) * 256u) {
                const size_t at = size_t(r) * N + j;
                if (mask[j] != 0u) {
                    const float f = table[as_type<ushort>(logits[at])];
                    const float sc = f / t - log(noise[at]);
                    bad |= isnan(sc) ? 1u : 0u;
                    if (sc > b1) {
                        b2 = max(b2, b1);
                        b1 = sc;
                        i1 = j;
                    } else {
                        b2 = max(b2, sc);
                    }
                } else {
                    const float h = hi8[at] == -INFINITY ? shi1[at] : min(shi1[at], shi2[at]);
                    bad |= isnan(h) ? 1u : 0u;
                    out = max(out, h);
                }
            }
            threadgroup float tb1[256];
            threadgroup uint ti1[256];
            threadgroup float tb2[256];
            threadgroup float tout[256];
            threadgroup uint tbad[256];
            tb1[tid] = b1;
            ti1[tid] = i1;
            tb2[tid] = b2;
            tout[tid] = out;
            tbad[tid] = bad;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = 128u; h > 0u; h >>= 1) {
                if (tid < h) {
                    const float ob1 = tb1[tid + h];
                    const uint oi1 = ti1[tid + h];
                    const float ob2 = tb2[tid + h];
                    if (ob1 > tb1[tid] || (ob1 == tb1[tid] && oi1 < ti1[tid])) {
                        tb2[tid] = max(max(tb2[tid], tb1[tid]), ob2);
                        tb1[tid] = ob1;
                        ti1[tid] = oi1;
                    } else {
                        tb2[tid] = max(tb2[tid], max(ob1, ob2));
                    }
                    tout[tid] = max(tout[tid], tout[tid + h]);
                    tbad[tid] |= tbad[tid + h];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                pb1[tg] = tb1[0];
                pi1[tg] = ti1[0];
                pb2[tg] = tb2[0];
                pout[tg] = tout[0];
                pbad[tg] = tbad[0];
            }
            """)

    /// Race certification, second pass (one thread per row): merges the row's partials; the row
    /// is certified when no score or bound was NaN, the best score and the row's hidden norm are
    /// finite, and the best beats the runner-up and every other row's upper bound by the margin.
    /// Equal best scores leave the runner-up equal to the best, so ties are never certified.
    private static let raceFinalKernel = MLXFast.metalKernel(
        name: "inkling2_certified_race_final",
        inputNames: ["pb1", "pi1", "pb2", "pout", "pbad", "margin", "norm"],
        outputNames: ["best", "certified"],
        source: """
            const uint r = thread_position_in_grid.x;
            float b1 = -INFINITY;
            uint i1 = 0xFFFFFFFFu;
            float b2 = -INFINITY;
            float out = -INFINITY;
            uint bad = 0u;
            for (uint g = 0; g < uint(G); g++) {
                const uint at = r * uint(G) + g;
                const float ob1 = pb1[at];
                const uint oi1 = pi1[at];
                const float ob2 = pb2[at];
                if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) {
                    b2 = max(max(b2, b1), ob2);
                    b1 = ob1;
                    i1 = oi1;
                } else {
                    b2 = max(b2, max(ob1, ob2));
                }
                out = max(out, pout[at]);
                bad |= pbad[at];
            }
            const float m = margin[r];
            const bool ok = bad == 0u && isfinite(b1) && isfinite(norm[r])
                && b1 - b2 > m && b1 - out > m;
            best[r] = int(i1);
            certified[r] = ok ? 1 : 0;
            """)

    /// Marks the listed rows (`[N]` uint32, 1 = listed).
    private static let maskKernel = MLXFast.metalKernel(
        name: "inkling2_certified_mask",
        inputNames: ["list", "count"],
        outputNames: ["mask"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i < count[0]) {
                mask[list[i]] = 1u;
            }
            """)

    private var cachedRowIndices: MLXArray?
    private let indicesLock = NSLock()
    private var rowIndices: MLXArray {
        indicesLock.withLock {
            if let cachedRowIndices { return cachedRowIndices }
            let indices = MLXArray(Array(UInt32(0) ..< UInt32(rows)), [rows])
            cachedRowIndices = indices
            return indices
        }
    }

    /// Tokens for `hidden` (`[R, K]` bf16, 1 <= R <= 64) as the default sampler would draw them
    /// from the full product's logits `F = softcap(rowProduct(h, W))`:
    /// - greedy rows: the first maximum of F (always certified);
    /// - other rows: `argmax(softmax(F / temperature) / noise)` with the sampler's own divisor and
    ///   noise. The bounds become score bounds `F / T - ln(noise)`; the exact candidates' best
    ///   score must beat the runner-up and every other row's upper bound by a margin covering
    ///   `fast::exp` and three roundings, because the softmax normalizer is never known. Rows
    ///   that miss the margin take the sampler's own ops over exact logits of every vocabulary
    ///   row, computed in the same graph (a list of all rows when needed, empty otherwise).
    public func select(
        _ hidden: MLXArray, greedy: [Bool], temperature: MLXArray?, noise: MLXArray?,
        liveRows: MLXArray? = nil
    ) -> Selection {
        precondition(greedy.count == hidden.dim(0), "one row kind per hidden row")
        guard let noise, greedy.contains(false) else { return self.greedy(hidden, liveRows: liveRows) }
        let r = hidden.dim(0)
        let norm = Self.upperNorm(hidden)
        let empty = MLXArray([UInt32(0)])
        let divisor = temperature ?? MLXArray.ones([r, 1], dtype: .float32)
        let greedyRows = MLXArray(greedy).reshaped([r, 1])
        // Margin in log units: fast::exp is within (3 + 2|y|) ulp with |y| <= 60 / T, plus the
        // product, the division and the score arithmetic; greedy rows need none.
        let margin = which(
            greedyRows, MLXArray(Float(0)),
            Float(1e-3) + Float(4 * 0x1p-23) * (Float(3) + Float(240) / divisor)
        ).squeezed(axis: -1)
        func scores(_ lo: MLXArray, _ hi: MLXArray) -> (MLXArray, MLXArray) {
            let out = Self.launch(
                Self.scoreKernel, "scoreKernel",
                [lo, hi, divisor, noise], template: [("N", rows)],
                grid: (r * rows, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[r, rows], [r, rows]], outputDTypes: [.float32, .float32])
            return (out[0], out[1])
        }

        // Stage 1: LM16-g32 int4 score bounds for every row.
        let (lo4, hi4) = bounds(
            codes4, scales4, rowScale4, bound4, bits: 4, hidden, norm, list: empty, count: empty,
            listed: false)
        let (sLo1, sHi1) = scores(lo4, hi4)
        let tau1 = sLo1.max(axis: -1)
        let (list1, count1) = compact(sHi1, tau1 - margin)

        // Stage 2: int8 score bounds for the stage-1 rows (-inf elsewhere).
        let (lo8, hi8) = bounds(
            codes8, scales8, rowScale4, bound8, bits: 8, hidden, norm, list: list1, count: count1,
            listed: true)
        let (sLo2, sHi2) = scores(lo8, hi8)
        let tau2 = maximum(tau1, sLo2.max(axis: -1))
        let (list2, count2) = compact(sHi2, tau2 - margin)

        // Stage 3: exact logits of the candidates; greedy rows pick the first maximum of F.
        let exactA = exactLogits(hidden, list: list2, count: count2)
        let picked = firstMaximum(exactA, list: list2, count: count2)

        // Temperature rows: certify the race among exact candidates against every other row.
        let mask = Self.launch(
            Self.maskKernel, "maskKernel",
            [list2, count2], template: [("N", rows)],
            grid: ((rows + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0)[0]
        let groups = Self.raceGroups
        let partial = Self.launch(
            Self.racePartialKernel, "racePartialKernel",
            [exactA, softcapTable, mask, noise, divisor, sHi1, sHi2, hi8],
            template: [("N", rows), ("G", groups)],
            grid: (r * groups * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r * groups], [r * groups], [r * groups], [r * groups], [r * groups]],
            outputDTypes: [.float32, .uint32, .float32, .float32, .uint32])
        let verdict = Self.launch(
            Self.raceFinalKernel, "raceFinalKernel",
            partial + [margin, norm], template: [("G", groups)],
            grid: (r, 1, 1), threadGroup: (r, 1, 1),
            outputShapes: [[r], [r]], outputDTypes: [.int32, .int32])
        let best = verdict[0]
        let certified = verdict[1] .!= Int32(0)
        let resolved = logicalOr(
            greedyRows.squeezed(axis: -1), Self.forceRaceFallback ? MLXArray(false) : certified)

        // Fallback: every vocabulary row exact (only when some row is unresolved), then the
        // sampler's ops: softmax(F / T) / noise, first maximum; non-finite flags of F.
        let fallbackCount = which(
            any(logicalNot(resolved)), MLXArray([UInt32(rows)]), MLXArray([UInt32(0)]))
        // One tile per threadgroup: the full pass runs at rowProduct's parallelism, and an empty
        // list costs one early exit per threadgroup.
        let exactB = exactLogits(
            hidden, list: rowIndices, count: fallbackCount, tileGroups: (rows + 7) / 8)
        let fB = softcapTable[exactB.view(dtype: .uint16).asType(.int32)]
        let xB = temperature.map { fB / $0 } ?? fB
        let fullToken = argMax(softmax(xB, axis: -1) / noise, axis: -1).asType(.int32)
        let fullFlag = isNaN(sum(fB - fB, axes: [1])).asType(.int32)

        let race = which(Self.forceRaceFallback ? MLXArray(false) : certified, best, fullToken)
        let tokens = which(greedyRows.squeezed(axis: -1), picked.tokens, race)
        let flags = which(resolved, picked.flags, fullFlag)
        return Selection(
            tokens: tokens, nonFinite: flags,
            candidateCounts: concatenated([count1, count2, fallbackCount], axis: 0))
    }

    // MARK: Primitives for other readers of the unembedding

    /// Which in-memory proxy of the unembedding bounds the products.
    public enum Proxy: Sendable {
        /// Symmetric int6 codes per 64 columns (0.375 of the bf16 bytes); meant for every row.
        case int6
        /// Symmetric int8 codes per 64 columns (0.5 of the bf16 bytes); tighter, meant for the
        /// rows a first pass left in reach.
        case int8
    }

    /// Bounds of `envelope.table[bf16(a)]` for every listed vocabulary row j, where
    /// `a = hidden[r] · w_j` is accumulated in FP32 in any order (`rowProduct`'s MMA tile, or a
    /// GEMM with FP32 accumulation; products of bf16 values are exact) and rounded to bf16 to
    /// nearest even.
    ///
    /// - `hidden`: `[R, K]` bf16, 1 <= R <= 64. One proxy read serves all R rows.
    /// - `envelope`: nil for the head's softcap (bounds of the engine's logits);
    ///   `Envelope.identity()` for bounds of the bf16 product itself; any other `Envelope` for
    ///   bounds of that map of it.
    /// - `rows`: nil bounds every vocabulary row; otherwise only the first `count[0]` entries of
    ///   the `[N]` uint32 list, and every other entry of both outputs is -inf.
    ///
    /// Returns `[R, N]` float32 `(lower, upper)`. A hidden row that is non-finite or holds a value
    /// above 1e30 in magnitude gets the envelope's extremes (the map's minimum and maximum over
    /// every non-NaN bf16 value: -inf and +inf for the identity), so every vocabulary row stays in
    /// reach of `candidates`.
    public func proxyBounds(
        _ hidden: MLXArray, proxy: Proxy = .int6, envelope: Envelope? = nil,
        rows list: (indices: MLXArray, count: MLXArray)? = nil
    ) -> (lower: MLXArray, upper: MLXArray) {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)),
            "proxy bounds need bf16 [1...64, K]")
        let empty = MLXArray([UInt32(0)])
        let (codes, scales, bound, bits) =
            proxy == .int6 ? (codes4, scales4, bound4, 4) : (codes8, scales8, bound8, 8)
        let out = bounds(
            codes, scales, rowScale4, bound, bits: bits, hidden, Self.upperNorm(hidden),
            list: list?.indices ?? empty, count: list?.count ?? empty, listed: list != nil,
            envelope: envelope)
        return (out.0, out.1)
    }

    /// The vocabulary rows j with `upper[r, j] >= threshold[r]` for some row r (`[R, N]` and `[R]`
    /// float32), as a device list: `indices` `[N]` uint32 (any order; the first `count[0]` are
    /// valid) and `count` `[1]` uint32. No host round trip.
    public func candidates(upper: MLXArray, atLeast threshold: MLXArray) -> (
        indices: MLXArray, count: MLXArray
    ) {
        precondition(
            upper.ndim == 2 && upper.dim(1) == rows && threshold.shape == [upper.dim(0)],
            "candidates need [R, N] upper bounds and [R] thresholds")
        let out = compact(upper.asType(.float32), threshold.asType(.float32))
        return (out.0, out.1)
    }

    /// The bf16 products `hidden[r] · w_j` of the listed vocabulary rows (the first `count[0]`
    /// entries of `indices`, `[N]` uint32), bit-equal to
    /// `Inkling2Kernels.rowProduct(hidden, transposedWeight: weight)` at those entries: the same
    /// MMA tile and K order, reading weight rows through the list. `hidden`: `[R, K]` bf16,
    /// 1 <= R <= 64. Returns `[R, N]` bf16; entries off the list are not written (undefined).
    public func exactProducts(_ hidden: MLXArray, indices: MLXArray, count: MLXArray) -> MLXArray {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)) && indices.shape == [rows]
                && indices.dtype == .uint32 && count.shape == [1] && count.dtype == .uint32,
            "exact products need bf16 [1...64, K], a [N] uint32 list and a [1] uint32 count")
        return exactLogits(hidden, list: indices, count: count)
    }

    /// Caches (by list identity) a contiguous LM16-g32 int4 slice of `list` rows (zero re-quantization).
    private func shortlistQ4(for list: MLXArray) -> (codes: MLXArray, scales: MLXArray, rowScale: MLXArray) {
        shortlistQ4Lock.withLock {
            if let c = cachedShortlistQ4, c.list === list { return (c.codes4, c.scales4, c.rowScale4) }
            let idx = list.asType(.int32)
            let c4 = take(codes4, idx, axis: 0)
            let s4 = take(scales4, idx, axis: 0)
            let rs4 = take(rowScale4, idx, axis: 0)
            eval(c4, s4, rs4)
            cachedShortlistQ4 = ShortlistQ4(list: list, codes4: c4, scales4: s4, rowScale4: rs4)
            return (c4, s4, rs4)
        }
    }

    /// Single-pass approximate unembedding `rows @ W_q^T` (`[V, N]` or `[V, M]` bf16) for DSpark.
    /// Listed non-8-bit calls gather contiguous LM16-g32 int4 rows (`-32%` DRAM vs int6, `+1.8 dB`
    /// SNR vs uniform Q4); unlisted or 8-bit calls reuse shared `codes4`/`codes8`.
    public func approximateBaseLogits(
        _ inputRows: MLXArray, bits: Int = 6, rows list: MLXArray? = nil
    ) -> MLXArray {
        precondition(
            (bits == 4 || bits == 5 || bits == 6 || bits == 8) && inputRows.ndim == 2
                && inputRows.dim(1) == columns && inputRows.dtype == .bfloat16 && inputRows.dim(0) > 0,
            "approximateBaseLogits needs bits 4, 5, 6 or 8 and bf16 [V, K]")
        if let list { precondition(list.ndim == 1 && list.dtype == .uint32 && list.dim(0) > 0) }
        let (codes, scales, rsc, effectiveBits, listed, listInput): (MLXArray, MLXArray, MLXArray, Int, Bool, MLXArray)
        let empty = Self.emptyU32, outCols = list?.dim(0) ?? rows
        if bits == 8 {
            (codes, scales, rsc, effectiveBits, listed, listInput) = (codes8, scales8, rowScale4, 8, list != nil, list ?? empty)
        } else if let list, Self.dsparkQ4Enabled {
            let q4 = shortlistQ4(for: list)
            (codes, scales, rsc, effectiveBits, listed, listInput) = (q4.codes, q4.scales, q4.rowScale, 4, false, empty)
        } else {
            (codes, scales, rsc, effectiveBits, listed, listInput) = (codes4, scales4, rowScale4, 4, list != nil, list ?? empty)
        }
        let v = inputRows.dim(0)
        if v == 1 || (v <= 4 && effectiveBits == 4 && !listed) {
            let fastQ4 = (effectiveBits == 4 && !listed)
            let bm = 4, tm = fastQ4 ? 4 : (effectiveBits == 4 ? 2 : 4)
            let groups = (outCols + tm * bm - 1) / (tm * bm), threads = 32 * bm
            return Self.launchCache.launch(
                LaunchKey(kind: 3, a: v, b: outCols, c: columns, d: (effectiveBits << 5) | (tm << 3) | (bm << 1) | (listed ? 1 : 0))
            ) {
                Self.dsparkBaseGemvKernel.prepare(
                    template: [
                        ("QB", effectiveBits), ("K", columns), ("N", outCols), ("TM", tm), ("BM", bm),
                        ("LISTED", listed), ("R_CONST", v),
                    ],
                    grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[v, outCols]], outputDTypes: [.bfloat16])
            }([codes, scales, rsc, inputRows, listInput])[0]
        }
        if v <= 64 {
            return approximateBaseLogitsChunk(
                inputRows, codes: codes, scales: scales, rowScale: rsc, bits: effectiveBits,
                list: listInput, outCols: outCols, listed: listed)
        }
        return concatenated(stride(from: 0, to: v, by: 64).map { start in
            approximateBaseLogitsChunk(
                inputRows[start ..< min(start + 64, v)], codes: codes, scales: scales, rowScale: rsc,
                bits: effectiveBits, list: listInput, outCols: outCols, listed: listed)
        }, axis: 0)
    }

    /// Optional-returning entry point for DSpark base logits (full vocab or listed shortlist rows).
    public func dsparkBaseLogits(_ x: MLXArray, bits: Int = 6, rows: MLXArray? = nil) -> MLXArray? {
        guard (bits == 4 || bits == 5 || bits == 6 || bits == 8), x.ndim == 2,
            x.dim(1) == columns, x.dtype == .bfloat16, x.dim(0) > 0
        else { return nil }
        if let rows, !(rows.ndim == 1 && rows.dtype == .uint32 && rows.dim(0) > 0) { return nil }
        return approximateBaseLogits(x, bits: bits, rows: rows)
    }

    /// Single-pass int6 approximate unembedding `rows @ W_int6^T` (`[V, N]` bf16).
    public func approximateBaseLogitsInt6(_ inputRows: MLXArray) -> MLXArray {
        approximateBaseLogits(inputRows, bits: 6)
    }

    /// Single-pass int8 approximate unembedding `rows @ W_int8^T` (`[V, N]` bf16).
    public func approximateBaseLogitsInt8(_ inputRows: MLXArray) -> MLXArray {
        approximateBaseLogits(inputRows, bits: 8)
    }

    private func approximateBaseLogitsChunk(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, rowScale: MLXArray, bits: Int,
        list: MLXArray, outCols: Int, listed: Bool
    ) -> MLXArray {
        let r = x.dim(0)
        let rb = r <= 8 ? 1 : 2
        let mTiles = r <= 8 ? 1 : (r + 15) / 16
        let nsg = 4
        let groups = (outCols + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * nsg
        return Self.dsparkBaseTileKernel(
            [codes, scales, rowScale, x, list],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", outCols), ("RB", rb),
                ("LISTED", listed),
            ],
            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[r, outCols]], outputDTypes: [.bfloat16])[0]
    }

    // MARK: Research check

    /// Compares certified tokens with the full product (`softcap(rowProduct(h, W))`, first maximum)
    /// on `hidden` (`[P, K]` bf16), `rowsPerCall` rows at a time, and checks that the softcap table
    /// and the exact-stage logits equal the full product's bits. Returns counters.
    public func selfCheck(_ hidden: MLXArray, rowsPerCall: Int, cap: Float) -> [String: Int] {
        var out = [
            "positions": 0, "token_mismatch": 0, "flag_mismatch": 0, "table_mismatch": 0,
            "exact_bit_mismatch": 0, "exact_rows_checked": 0, "stage2_rows_max": 0,
            "exact_rows_max": 0, "stage2_rows_sum": 0, "exact_rows_sum": 0,
        ]
        let p = hidden.dim(0)
        for start in stride(from: 0, to: p, by: rowsPerCall) {
            let h = hidden[start ..< min(p, start + rowsPerCall)]
            let r = h.dim(0)
            let full = Inkling2Kernels.$override.withValue(true) {
                Inkling2Kernels.rowProduct(h, transposedWeight: weight)!
            }
            let logits = Inkling2Math.softcap(full.asType(.float32), cap)
            let reference = argMax(logits, axis: -1).asType(.int32)
            let referenceFlags = CBv2NonFiniteLogitsMirror.flags(logits)
            let detailed = greedyDetailed(h)
            let viaTable = softcapTable[full.view(dtype: .uint16).asType(.int32)]
            eval(
                reference, referenceFlags, detailed.selection.tokens, detailed.selection.nonFinite,
                detailed.exact, detailed.list, detailed.count, viaTable, logits,
                detailed.selection.candidateCounts)
            out["positions"]! += r
            out["token_mismatch"]! += Int(
                sum((reference .!= detailed.selection.tokens).asType(.int32)).item(Int32.self))
            out["flag_mismatch"]! += Int(
                sum((referenceFlags .!= detailed.selection.nonFinite).asType(.int32)).item(
                    Int32.self))
            out["table_mismatch"]! += Int(
                sum((viaTable.view(dtype: .uint32) .!= logits.view(dtype: .uint32)).asType(.int32))
                    .item(Int32.self))
            let counts = detailed.selection.candidateCounts.asArray(UInt32.self).map(Int.init)
            out["stage2_rows_max"] = max(out["stage2_rows_max"]!, counts[0])
            out["exact_rows_max"] = max(out["exact_rows_max"]!, counts[1])
            out["stage2_rows_sum"]! += counts[0]
            out["exact_rows_sum"]! += counts[1]
            let listed = detailed.list[0 ..< counts[1]].asType(.int32)
            let mine = take(detailed.exact, listed, axis: 1).view(dtype: .uint16)
            let theirs = take(full, listed, axis: 1).view(dtype: .uint16)
            out["exact_bit_mismatch"]! += Int(
                sum((mine .!= theirs).asType(.int32)).item(Int32.self))
            out["exact_rows_checked"]! += counts[1] * r
        }
        return out
    }
}

extension Inkling2CertifiedHead {
    /// Research check for temperature-only rows: `select` against the default sampler's ops on the
    /// full product (`argmax(softmax(F / T) / noise)`, noise from keyed uniforms), `rowsPerCall`
    /// rows at a time. Counts token and flag mismatches and calls that needed the fallback.
    public func selfCheckRace(
        _ hidden: MLXArray, rowsPerCall: Int, cap: Float, temperature: Float, seed: UInt64
    ) -> [String: Int] {
        var out = [
            "positions": 0, "token_mismatch": 0, "flag_mismatch": 0, "fallback_calls": 0,
            "calls": 0, "exact_rows_sum": 0, "exact_rows_max": 0,
        ]
        let p = hidden.dim(0)
        for start in stride(from: 0, to: p, by: rowsPerCall) {
            let h = hidden[start ..< min(p, start + rowsPerCall)]
            let r = h.dim(0)
            let full = Inkling2Kernels.$override.withValue(true) {
                Inkling2Kernels.rowProduct(h, transposedWeight: weight)!
            }
            let f = Inkling2Math.softcap(full.asType(.float32), cap)
            let t = MLXArray.full([r, 1], values: MLXArray(temperature))
            let u = MLXRandom.uniform(
                low: Float(0), high: Float(1), [r, rows], key: MLXRandom.key(seed &+ UInt64(start)))
            let noise = SamplerV2.exponentialNoise(fromUniform: u)
            let reference = argMax(softmax(f / t, axis: -1) / noise, axis: -1).asType(.int32)
            let referenceFlags = CBv2NonFiniteLogitsMirror.flags(f)
            let s = select(
                h, greedy: Array(repeating: false, count: r), temperature: t, noise: noise)
            eval(reference, referenceFlags, s.tokens, s.nonFinite, s.candidateCounts)
            let counts = s.candidateCounts.asArray(UInt32.self).map(Int.init)
            out["positions"]! += r
            out["calls"]! += 1
            out["token_mismatch"]! += Int(
                sum((reference .!= s.tokens).asType(.int32)).item(Int32.self))
            out["flag_mismatch"]! += Int(
                sum((referenceFlags .!= s.nonFinite).asType(.int32)).item(Int32.self))
            out["fallback_calls"]! += counts[2] > 0 ? 1 : 0
            out["exact_rows_sum"]! += counts[1]
            out["exact_rows_max"] = max(out["exact_rows_max"]!, counts[1])
        }
        return out
    }
}

/// The engine's non-finite rule (`CBv2NonFiniteLogits.flags`), for the research check.
enum CBv2NonFiniteLogitsMirror {
    static func flags(_ logits: MLXArray) -> MLXArray {
        isNaN(sum(logits - logits, axes: [1])).asType(.int32)
    }
}

/// Lazily built certified head of one model (built once, under a lock).
final class Inkling2CertifiedHeadCell: @unchecked Sendable {
    private let lock = NSLock()
    private var head: Inkling2CertifiedHead?
    private var failed = false

    func get(_ make: () throws -> Inkling2CertifiedHead) -> Inkling2CertifiedHead? {
        lock.withLock {
            if let head { return head }
            if failed { return nil }
            do {
                head = try make()
            } catch {
                failed = true
            }
            return head
        }
    }
}

extension Inkling2Model: CBv2CertifiedTokenModel {
    /// `DARKBLOOM_INKLING2_CERTIFIED=0` keeps every step on the full product.
    static let certifiedEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Largest decode batch that takes the certified path (`DARKBLOOM_INKLING2_CERTIFIED_ROWS`).
    /// M5 Max (2026-11-21, idle GPU, decode kernels on): greedy steps save 1.19 / 0.91 / 0.83 /
    /// 0.69 / 0.57 / 0.45 / 0.36 / 0.29 ms at 1-8 rows and cost 0.62 ms at 16.
    static let certifiedRowLimit: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED_ROWS"]
        return raw.flatMap(Int.init).map { max(0, min($0, 64)) } ?? 8
    }()

    /// Largest step with temperature-only rows that takes the certified path
    /// (`DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS`). Same M5 Max run, fused race kernels: 0.84 / 0.67 /
    /// 0.72 / 0.65 / 0.66 / 0.63 / 0.63 / 0.62 ms saved at 1-8 rows, about break-even at 16.
    static let certifiedRaceRowLimit: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS"]
        return raw.flatMap(Int.init).map { max(0, min($0, 64)) } ?? 8
    }()

    public var cbv2SupportsCertifiedTokens: Bool { Self.certifiedEnabled }

    public var cbv2CertifiedVocabularySize: Int { lmHead.weight.dim(0) }

    /// The certified head of this model, built from `lm_head` on first use.
    func certifiedHeadIfSupported() -> Inkling2CertifiedHead? {
        guard Self.certifiedEnabled, type(of: lmHead) == Linear.self, lmHead.bias == nil,
            lmHead.weight.dtype == .bfloat16
        else { return nil }
        let cap = configuration.text.finalLogitSoftcap
        return certifiedHead.get({
            try Inkling2CertifiedHead(weight: lmHead.weight) { Inkling2Math.softcap($0, cap) }
        })
    }

    /// Builds the head and compiles every kernel variant it can use for 1 ... 64 rows (decode rows,
    /// verify windows and the drafter's primitives alike), so no request pays the build or a
    /// compile.
    public func cbv2WarmCertifiedTokens() {
        certifiedHeadIfSupported()?.warm()
    }

    /// Placeholder logits when this forward's `CBv2CertifiedTokenRequest` is fulfilled from
    /// `hidden` (`[B, W, K]`: decode steps, `W` 1, and greedy verify windows, one request row per
    /// window position in row-major order); nil when the full product must run. The full product it stands in
    /// for is `softcap(rowProduct(hidden, lm_head))`, so the offer is taken only where `logits`
    /// would use `rowProduct`.
    func certifiedLogits(_ hidden: MLXArray) -> MLXArray? {
        guard let request = CBv2CertifiedTokenRequest.current, !request.isFulfilled,
            Inkling2RowExact.active, Inkling2Kernels.active,
            hidden.ndim == 3, hidden.dim(0) * hidden.dim(1) == request.rows,
            request.rows <= Self.certifiedRowLimit, hidden.dtype == .bfloat16,
            !request.greedy.contains(false) || request.rows <= Self.certifiedRaceRowLimit,
            lmHead.weight.dim(1) == hidden.dim(2),
            request.vocabularySize == lmHead.weight.dim(0),
            let head = certifiedHeadIfSupported()
        else { return nil }
        let selection = head.select(
            hidden.reshaped(request.rows, hidden.dim(2)),
            greedy: request.greedy, temperature: request.temperature, noise: request.noise,
            liveRows: Inkling2CertifiedHead.currentLiveRows?.array ?? CBv2MTPVerificationRowLimit.current?.array)
        request.fulfill(
            tokens: selection.tokens, nonFinite: selection.nonFinite,
            candidateCounts: selection.candidateCounts)
        return MLXArray.zeros([hidden.dim(0), hidden.dim(1), 1], dtype: .float32)
    }
}
