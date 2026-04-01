package io.jpanda.vector;

import io.jpanda.Series;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * SIMD-accelerated numeric operations using the Java Vector API
 * ({@code jdk.incubator.vector}, JEP 448).
 *
 * <p>All methods operate on primitive {@code float[]} arrays for maximum
 * throughput, and fall back to scalar loops for the tail elements that
 * don't fit in a full SIMD lane.
 *
 * <h2>Typical use-cases (AI/ML)</h2>
 * <ul>
 *   <li>Dot product / cosine similarity for embeddings</li>
 *   <li>Element-wise addition / subtraction / multiplication for feature engineering</li>
 *   <li>Euclidean distance (L2) between feature vectors</li>
 *   <li>L1 / L2 norm</li>
 *   <li>Sigmoid / ReLU activation functions</li>
 *   <li>Min–max and z-score normalization</li>
 * </ul>
 *
 * <p>The preferred species is chosen at class-load time via
 * {@link FloatVector#SPECIES_PREFERRED}, which selects the widest lane
 * width supported by the CPU (128-bit on SSE2, 256-bit on AVX2, 512-bit on AVX-512).
 */
public final class VectorOps {

    /** The widest FloatVector species the JVM+CPU supports at runtime. */
    public static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

    private VectorOps() { /* utility class */ }

    // -------------------------------------------------------------------------
    // Dot product
    // -------------------------------------------------------------------------

    /**
     * Computes the dot product of two float arrays using SIMD lanes.
     *
     * <p>Complexity: O(n/lane_width) SIMD iterations + O(n % lane_width) scalar.
     *
     * @param a first vector
     * @param b second vector
     * @return a · b
     */
    public static float dot(float[] a, float[] b) {
        checkSameLength(a, b);
        int len  = a.length;
        int step = SPECIES.length();
        FloatVector acc = FloatVector.zero(SPECIES);
        int i = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, i);
            FloatVector vb = FloatVector.fromArray(SPECIES, b, i);
            acc = va.fma(vb, acc);   // fused multiply-add: acc += va * vb
        }
        float result = acc.reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) result += a[i] * b[i];   // scalar tail
        return result;
    }

    // -------------------------------------------------------------------------
    // Norms
    // -------------------------------------------------------------------------

    /** Returns the L2 (Euclidean) norm of a float vector: ‖v‖₂ */
    public static float norm2(float[] v) {
        return (float) Math.sqrt(dot(v, v));
    }

    /** Returns the L1 (Manhattan) norm: ‖v‖₁ = Σ|vᵢ| */
    public static float norm1(float[] v) {
        int len  = v.length;
        int step = SPECIES.length();
        FloatVector acc = FloatVector.zero(SPECIES);
        int i = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            FloatVector va = FloatVector.fromArray(SPECIES, v, i);
            acc = acc.add(va.abs());
        }
        float result = acc.reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) result += Math.abs(v[i]);
        return result;
    }

    // -------------------------------------------------------------------------
    // Cosine similarity
    // -------------------------------------------------------------------------

    /**
     * Computes the cosine similarity between two vectors.
     *
     * <pre>{@code cosine(a, b) = dot(a, b) / (‖a‖₂ × ‖b‖₂)}</pre>
     *
     * @return value in [-1, 1], or 0.0 if either vector is zero
     */
    public static float cosineSimilarity(float[] a, float[] b) {
        float dotAB  = dot(a, b);
        float normA  = norm2(a);
        float normB  = norm2(b);
        if (normA == 0f || normB == 0f) return 0f;
        return dotAB / (normA * normB);
    }

    // -------------------------------------------------------------------------
    // Euclidean distance
    // -------------------------------------------------------------------------

    /**
     * Computes the Euclidean (L2) distance between two vectors:
     * {@code sqrt(Σ(aᵢ − bᵢ)²)}.
     */
    public static float euclideanDistance(float[] a, float[] b) {
        checkSameLength(a, b);
        int len  = a.length;
        int step = SPECIES.length();
        FloatVector acc = FloatVector.zero(SPECIES);
        int i = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, i);
            FloatVector vb = FloatVector.fromArray(SPECIES, b, i);
            FloatVector diff = va.sub(vb);
            acc = diff.fma(diff, acc);
        }
        float result = acc.reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) { float d = a[i] - b[i]; result += d * d; }
        return (float) Math.sqrt(result);
    }

    // -------------------------------------------------------------------------
    // Element-wise arithmetic
    // -------------------------------------------------------------------------

    /**
     * Element-wise addition: result[i] = a[i] + b[i].
     */
    public static float[] add(float[] a, float[] b) {
        checkSameLength(a, b);
        float[] out = new float[a.length];
        elementWise(a, b, out, VectorOperators.ADD);
        return out;
    }

    /**
     * Element-wise subtraction: result[i] = a[i] - b[i].
     */
    public static float[] sub(float[] a, float[] b) {
        checkSameLength(a, b);
        float[] out = new float[a.length];
        elementWise(a, b, out, VectorOperators.SUB);
        return out;
    }

    /**
     * Element-wise multiplication (Hadamard product): result[i] = a[i] × b[i].
     */
    public static float[] mul(float[] a, float[] b) {
        checkSameLength(a, b);
        float[] out = new float[a.length];
        elementWise(a, b, out, VectorOperators.MUL);
        return out;
    }

    /**
     * Element-wise division: result[i] = a[i] / b[i].
     */
    public static float[] div(float[] a, float[] b) {
        checkSameLength(a, b);
        float[] out = new float[a.length];
        elementWise(a, b, out, VectorOperators.DIV);
        return out;
    }

    /** Scalar multiply: result[i] = a[i] * scalar. */
    public static float[] scale(float[] a, float scalar) {
        int len  = a.length;
        int step = SPECIES.length();
        float[] out = new float[len];
        FloatVector vs = FloatVector.broadcast(SPECIES, scalar);
        int i = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, i);
            va.mul(vs).intoArray(out, i);
        }
        for (; i < len; i++) out[i] = a[i] * scalar;
        return out;
    }

    /** Scalar add: result[i] = a[i] + scalar. */
    public static float[] addScalar(float[] a, float scalar) {
        int len  = a.length;
        int step = SPECIES.length();
        float[] out = new float[len];
        FloatVector vs = FloatVector.broadcast(SPECIES, scalar);
        int i = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, i);
            va.add(vs).intoArray(out, i);
        }
        for (; i < len; i++) out[i] = a[i] + scalar;
        return out;
    }

    // -------------------------------------------------------------------------
    // Activation functions (ML)
    // -------------------------------------------------------------------------

    /**
     * ReLU activation: result[i] = max(0, a[i]).
     */
    public static float[] relu(float[] a) {
        int len  = a.length;
        int step = SPECIES.length();
        float[] out = new float[len];
        FloatVector zero = FloatVector.zero(SPECIES);
        int i = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, i);
            va.max(zero).intoArray(out, i);
        }
        for (; i < len; i++) out[i] = Math.max(0f, a[i]);
        return out;
    }

    /**
     * Sigmoid activation: result[i] = 1 / (1 + e^{-a[i]}).
     * Computed scalar since transcendentals don't vectorize natively
     * in the incubator API, but results are written in SIMD-friendly order.
     */
    public static float[] sigmoid(float[] a) {
        float[] out = new float[a.length];
        for (int i = 0; i < a.length; i++) out[i] = 1f / (1f + (float) Math.exp(-a[i]));
        return out;
    }

    /**
     * Tanh activation: result[i] = tanh(a[i]).
     */
    public static float[] tanh(float[] a) {
        float[] out = new float[a.length];
        for (int i = 0; i < a.length; i++) out[i] = (float) Math.tanh(a[i]);
        return out;
    }

    // -------------------------------------------------------------------------
    // Normalization
    // -------------------------------------------------------------------------

    /**
     * Min–max normalization to [0, 1]:
     * {@code (x - min) / (max - min)}.
     *
     * <p>Returns the input unchanged if min == max.
     */
    public static float[] minMaxNormalize(float[] a) {
        float min = a[0], max = a[0];
        for (float v : a) { if (v < min) min = v; if (v > max) max = v; }
        float range = max - min;
        if (range == 0f) return a.clone();
        float[] out = sub(a, broadcast(min, a.length));
        return scale(out, 1f / range);
    }

    /**
     * Z-score (standard-score) normalization:
     * {@code (x - mean) / std}.
     *
     * <p>Returns the input unchanged if std ≈ 0.
     */
    public static float[] zScoreNormalize(float[] a) {
        double sum = 0;
        for (float v : a) sum += v;
        float mean = (float) (sum / a.length);
        float[] centered = sub(a, broadcast(mean, a.length));
        double ss = 0;
        for (float v : centered) ss += (double) v * v;
        float std = (float) Math.sqrt(ss / a.length);
        if (std < 1e-12f) return a.clone();
        return scale(centered, 1f / std);
    }

    // -------------------------------------------------------------------------
    // Reduction utilities
    // -------------------------------------------------------------------------

    /** Returns the sum of all elements. */
    public static float sum(float[] a) {
        int len  = a.length;
        int step = SPECIES.length();
        FloatVector acc = FloatVector.zero(SPECIES);
        int i = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            acc = acc.add(FloatVector.fromArray(SPECIES, a, i));
        }
        float result = acc.reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) result += a[i];
        return result;
    }

    /** Returns the arithmetic mean of all elements. */
    public static float mean(float[] a) {
        return a.length == 0 ? Float.NaN : sum(a) / a.length;
    }

    // -------------------------------------------------------------------------
    // Series-level helpers
    // -------------------------------------------------------------------------

    /**
     * Computes cosine similarity between two numeric Series.
     *
     * @param a a FLOAT32 or FLOAT64 Series
     * @param b a FLOAT32 or FLOAT64 Series
     * @return cosine similarity score
     */
    public static float cosineSimilarity(Series<?> a, Series<?> b) {
        return cosineSimilarity(a.toFloatArray(), b.toFloatArray());
    }

    /**
     * Computes the Euclidean distance between two numeric Series.
     */
    public static float euclideanDistance(Series<?> a, Series<?> b) {
        return euclideanDistance(a.toFloatArray(), b.toFloatArray());
    }

    /**
     * Z-score normalizes a numeric Series, returning a new FLOAT64 Series.
     */
    public static Series<Double> zScoreNormalize(Series<?> s) {
        float[] norm = zScoreNormalize(s.toFloatArray());
        double[] d = new double[norm.length];
        for (int i = 0; i < norm.length; i++) d[i] = norm[i];
        return Series.ofDoubles(s.name(), d).reindex(s.index());
    }

    /**
     * Min–max normalizes a numeric Series to [0, 1].
     */
    public static Series<Double> minMaxNormalize(Series<?> s) {
        float[] norm = minMaxNormalize(s.toFloatArray());
        double[] d = new double[norm.length];
        for (int i = 0; i < norm.length; i++) d[i] = norm[i];
        return Series.ofDoubles(s.name(), d).reindex(s.index());
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    private static void elementWise(float[] a, float[] b, float[] out,
                                    VectorOperators.Binary op) {
        int len  = a.length;
        int step = SPECIES.length();
        int i    = 0;
        for (; i < SPECIES.loopBound(len); i += step) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, i);
            FloatVector vb = FloatVector.fromArray(SPECIES, b, i);
            va.lanewise(op, vb).intoArray(out, i);
        }
        for (; i < len; i++) {
            out[i] = switch (op.toString()) {
                case "ADD" -> a[i] + b[i];
                case "SUB" -> a[i] - b[i];
                case "MUL" -> a[i] * b[i];
                case "DIV" -> a[i] / b[i];
                default    -> throw new UnsupportedOperationException("Unknown op: " + op);
            };
        }
    }

    private static float[] broadcast(float value, int length) {
        float[] out = new float[length];
        int step = SPECIES.length();
        FloatVector vs = FloatVector.broadcast(SPECIES, value);
        int i = 0;
        for (; i < SPECIES.loopBound(length); i += step) vs.intoArray(out, i);
        for (; i < length; i++) out[i] = value;
        return out;
    }

    private static void checkSameLength(float[] a, float[] b) {
        if (a.length != b.length)
            throw new IllegalArgumentException(
                "Vector length mismatch: " + a.length + " vs " + b.length);
    }
}
