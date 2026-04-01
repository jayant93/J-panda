package io.jpanda;

import io.jpanda.vector.VectorOps;
import org.junit.Test;
import static org.junit.Assert.*;

public class VectorOpsTest {

    private static final float  FTOL = 1e-5f;
    private static final double DTOL = 1e-5;

    // ── helpers ──────────────────────────────────────────────────────────────

    private static void assertFloatArrayEquals(float[] expected, float[] actual, float delta) {
        assertEquals("length mismatch", expected.length, actual.length);
        for (int i = 0; i < expected.length; i++)
            assertEquals("index " + i, expected[i], actual[i], delta);
    }

    // ── Dot product ──────────────────────────────────────────────────────────

    @Test
    public void dotProduct() {
        float[] a = {1f, 2f, 3f};
        float[] b = {4f, 5f, 6f};
        assertEquals(32f, VectorOps.dot(a, b), FTOL);
    }

    @Test
    public void dotProductZero() {
        float[] a = {1f, 0f, 0f};
        float[] b = {0f, 1f, 0f};
        assertEquals(0f, VectorOps.dot(a, b), FTOL);
    }

    @Test
    public void dotProductLargeArray() {
        int n = 1024;
        float[] a = new float[n];
        float[] b = new float[n];
        float expected = 0;
        for (int i = 0; i < n; i++) {
            a[i] = i * 0.001f;
            b[i] = (n - i) * 0.001f;
            expected += a[i] * b[i];
        }
        assertEquals(expected, VectorOps.dot(a, b), 1e-2f);
    }

    // ── Norms ─────────────────────────────────────────────────────────────────

    @Test
    public void norm2() {
        float[] v = {3f, 4f};
        assertEquals(5f, VectorOps.norm2(v), FTOL);
    }

    @Test
    public void norm1() {
        float[] v = {-1f, 2f, -3f, 4f};
        assertEquals(10f, VectorOps.norm1(v), FTOL);
    }

    // ── Cosine similarity ─────────────────────────────────────────────────────

    @Test
    public void cosineSimilarityParallel() {
        float[] a = {1f, 0f, 0f};
        float[] b = {1f, 0f, 0f};
        assertEquals(1.0f, VectorOps.cosineSimilarity(a, b), FTOL);
    }

    @Test
    public void cosineSimilarityOrthogonal() {
        float[] a = {1f, 0f};
        float[] b = {0f, 1f};
        assertEquals(0.0f, VectorOps.cosineSimilarity(a, b), FTOL);
    }

    @Test
    public void cosineSimilarityOpposite() {
        float[] a = { 1f, 0f};
        float[] b = {-1f, 0f};
        assertEquals(-1.0f, VectorOps.cosineSimilarity(a, b), FTOL);
    }

    // ── Euclidean distance ────────────────────────────────────────────────────

    @Test
    public void euclideanDistance() {
        float[] a = {0f, 0f};
        float[] b = {3f, 4f};
        assertEquals(5f, VectorOps.euclideanDistance(a, b), FTOL);
    }

    @Test
    public void euclideanDistanceSamePoint() {
        float[] a = {1f, 2f, 3f};
        assertEquals(0f, VectorOps.euclideanDistance(a, a), FTOL);
    }

    // ── Element-wise ops ──────────────────────────────────────────────────────

    @Test
    public void elementWiseAdd() {
        float[] a = {1f, 2f, 3f};
        float[] b = {4f, 5f, 6f};
        assertFloatArrayEquals(new float[]{5f, 7f, 9f}, VectorOps.add(a, b), FTOL);
    }

    @Test
    public void elementWiseSub() {
        float[] a = {4f, 5f, 6f};
        float[] b = {1f, 2f, 3f};
        assertFloatArrayEquals(new float[]{3f, 3f, 3f}, VectorOps.sub(a, b), FTOL);
    }

    @Test
    public void elementWiseMul() {
        float[] a = {2f, 3f, 4f};
        float[] b = {5f, 6f, 7f};
        assertFloatArrayEquals(new float[]{10f, 18f, 28f}, VectorOps.mul(a, b), FTOL);
    }

    @Test
    public void scale() {
        float[] a = {1f, 2f, 3f};
        assertFloatArrayEquals(new float[]{2f, 4f, 6f}, VectorOps.scale(a, 2f), FTOL);
    }

    // ── Activation functions ──────────────────────────────────────────────────

    @Test
    public void relu() {
        float[] a = {-2f, -1f, 0f, 1f, 2f};
        assertFloatArrayEquals(new float[]{0f, 0f, 0f, 1f, 2f}, VectorOps.relu(a), FTOL);
    }

    @Test
    public void sigmoid() {
        float[] a = {0f};
        assertEquals(0.5f, VectorOps.sigmoid(a)[0], FTOL);
    }

    @Test
    public void tanhActivation() {
        float[] a = {0f};
        assertEquals(0f, VectorOps.tanh(a)[0], FTOL);
    }

    // ── Normalization ─────────────────────────────────────────────────────────

    @Test
    public void minMaxNormalize() {
        float[] a = {0f, 5f, 10f};
        float[] r = VectorOps.minMaxNormalize(a);
        assertEquals(0f,  r[0], FTOL);
        assertEquals(0.5f, r[1], FTOL);
        assertEquals(1.0f, r[2], FTOL);
    }

    @Test
    public void zScoreNormalize() {
        float[] a = {2f, 4f, 4f, 4f, 5f, 5f, 7f, 9f};
        float[] r = VectorOps.zScoreNormalize(a);
        float sum = 0;
        for (float v : r) sum += v;
        assertEquals(0f, sum / r.length, 0.01f);
    }

    // ── Reductions ────────────────────────────────────────────────────────────

    @Test
    public void sumReduction() {
        float[] a = {1f, 2f, 3f, 4f, 5f};
        assertEquals(15f, VectorOps.sum(a), FTOL);
    }

    @Test
    public void meanReduction() {
        float[] a = {1f, 2f, 3f, 4f, 5f};
        assertEquals(3f, VectorOps.mean(a), FTOL);
    }

    // ── Series-level helpers ──────────────────────────────────────────────────

    @Test
    public void seriesCosineSimilarity() {
        Series<Double> a = Series.ofDoubles("a", new double[]{1, 0, 0});
        Series<Double> b = Series.ofDoubles("b", new double[]{1, 0, 0});
        assertEquals(1.0f, VectorOps.cosineSimilarity(a, b), FTOL);
    }

    @Test
    public void seriesZScoreNormalize() {
        Series<Double> s    = Series.ofDoubles("s", new double[]{2, 4, 4, 4, 5, 5, 7, 9});
        Series<Double> norm = VectorOps.zScoreNormalize(s);
        assertEquals(s.size(), norm.size());
        assertEquals(0.0, norm.mean(), 0.01);
    }

    @Test
    public void seriesMinMaxNormalize() {
        Series<Double> s    = Series.ofDoubles("s", new double[]{0, 5, 10});
        Series<Double> norm = VectorOps.minMaxNormalize(s);
        assertEquals(0.0, norm.iloc(0), 1e-5);
        assertEquals(1.0, norm.iloc(2), 1e-5);
    }

    @Test
    public void speciesInfo() {
        assertNotNull(VectorOps.SPECIES);
        assertTrue(VectorOps.SPECIES.length() > 0);
    }
}
