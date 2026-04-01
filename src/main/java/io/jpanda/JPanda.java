package io.jpanda;

import io.jpanda.io.CsvReader;
import io.jpanda.io.CsvWriter;
import io.jpanda.vector.VectorOps;
import jdk.incubator.vector.FloatVector;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Path;
import java.util.*;

/**
 * Main entry point and factory for the <strong>J-Panda</strong> library —
 * a Java port of Python's <em>pandas</em> with SIMD acceleration via the
 * Java Vector API (JEP 448 / {@code jdk.incubator.vector}).
 *
 * <h2>Quick start</h2>
 * <pre>{@code
 * // Read CSV
 * DataFrame df = JPanda.readCsv("employees.csv");
 *
 * // Create from map
 * DataFrame df2 = JPanda.dataFrame(Map.of(
 *     "name",   List.of("Alice", "Bob", "Carol"),
 *     "salary", List.of(90_000, 75_000, 120_000)
 * ));
 *
 * // Descriptive stats
 * System.out.println(df2.describe());
 *
 * // Group-by aggregation
 * DataFrame byDept = df.groupBy("department")
 *                      .agg("salary", GroupBy.AGG_MEAN, "avg_salary");
 *
 * // SIMD dot product (AI/ML)
 * float[] a = {1f, 2f, 3f};
 * float[] b = {4f, 5f, 6f};
 * float dot = JPanda.dot(a, b);   // 32.0
 * }</pre>
 */
public final class JPanda {

    // -------------------------------------------------------------------------
    // Library version
    // -------------------------------------------------------------------------

    public static final String VERSION = "1.0.0";

    private JPanda() {}

    // -------------------------------------------------------------------------
    // DataFrame factories
    // -------------------------------------------------------------------------

    /**
     * Creates a DataFrame from a column-name → values map.
     * All value lists must have the same length.
     *
     * @param columnData map of column name → list of values
     * @return new DataFrame
     */
    public static DataFrame dataFrame(Map<String, List<?>> columnData) {
        return DataFrame.of(columnData);
    }

    /**
     * Creates a DataFrame from a list of row-records (maps).
     * Columns are inferred from the keys of the first record.
     *
     * @param records list of row maps
     * @return new DataFrame
     */
    public static DataFrame fromRecords(List<Map<String, Object>> records) {
        return DataFrame.fromRecords(records);
    }

    /**
     * Creates a DataFrame from a list of {@link Series} (one per column).
     *
     * @param series list of Series, each becoming one column
     * @return new DataFrame
     */
    public static DataFrame fromSeries(List<Series<?>> series) {
        return DataFrame.fromSeries(series);
    }

    // -------------------------------------------------------------------------
    // Series factories
    // -------------------------------------------------------------------------

    /** Creates a Series from a list. */
    public static <T> Series<T> series(String name, List<T> values) {
        return Series.of(name, values);
    }

    /** Creates a Series from a list with an explicit index. */
    public static <T> Series<T> series(String name, List<T> values, Index index) {
        return Series.of(name, values, index);
    }

    /** Creates a float64 Series from a double array. */
    public static Series<Double> series(String name, double[] values) {
        return Series.ofDoubles(name, values);
    }

    /** Creates an int32 Series from an int array. */
    public static Series<Integer> series(String name, int[] values) {
        return Series.ofInts(name, values);
    }

    // -------------------------------------------------------------------------
    // Index factories
    // -------------------------------------------------------------------------

    /** Creates a RangeIndex of length {@code n}. */
    public static Index rangeIndex(int n)      { return Index.range(n); }

    /** Creates an Index from explicit labels. */
    public static Index index(Object... labels) { return Index.of(labels); }

    // -------------------------------------------------------------------------
    // I/O
    // -------------------------------------------------------------------------

    /**
     * Reads a CSV file and returns a DataFrame.
     * Equivalent to {@code pandas.read_csv(path)}.
     *
     * @param path path to the CSV file
     * @return parsed DataFrame
     * @throws IOException on I/O error
     */
    public static DataFrame readCsv(String path) throws IOException {
        return new CsvReader().read(path);
    }

    /**
     * Reads a CSV file using a fully configured {@link CsvReader}.
     *
     * @param path   path to the CSV file
     * @param reader configured CsvReader instance
     * @return parsed DataFrame
     * @throws IOException on I/O error
     */
    public static DataFrame readCsv(String path, CsvReader reader) throws IOException {
        return reader.read(path);
    }

    /**
     * Reads CSV from an InputStream (e.g. classpath resource).
     *
     * @param is     the input stream
     * @param reader configured CsvReader
     * @return parsed DataFrame
     * @throws IOException on I/O error
     */
    public static DataFrame readCsv(InputStream is, CsvReader reader) throws IOException {
        return reader.read(is);
    }

    /**
     * Writes a DataFrame to a CSV file.
     * Equivalent to {@code df.to_csv(path)}.
     *
     * @param df   the DataFrame to write
     * @param path destination file path
     * @throws IOException on I/O error
     */
    public static void toCsv(DataFrame df, String path) throws IOException {
        new CsvWriter().write(df, path);
    }

    /**
     * Writes a DataFrame to a CSV file using a configured {@link CsvWriter}.
     *
     * @param df     the DataFrame to write
     * @param path   destination file path
     * @param writer configured CsvWriter
     * @throws IOException on I/O error
     */
    public static void toCsv(DataFrame df, String path, CsvWriter writer) throws IOException {
        writer.write(df, path);
    }

    // -------------------------------------------------------------------------
    // concat / merge helpers
    // -------------------------------------------------------------------------

    /**
     * Concatenates DataFrames vertically (axis=0).
     * Analogous to {@code pandas.concat(frames, axis=0)}.
     *
     * @param frames frames to concatenate
     * @return combined DataFrame
     */
    public static DataFrame concat(List<DataFrame> frames) {
        return DataFrame.concat(frames);
    }

    // -------------------------------------------------------------------------
    // SIMD / Vector API shortcuts
    // -------------------------------------------------------------------------

    /**
     * SIMD dot product of two float arrays.
     * Uses the Java Vector API (JEP 448) for SIMD-accelerated computation.
     *
     * @param a first vector
     * @param b second vector
     * @return dot product a·b
     */
    public static float dot(float[] a, float[] b) {
        return VectorOps.dot(a, b);
    }

    /**
     * Cosine similarity between two float arrays.
     *
     * @param a first embedding vector
     * @param b second embedding vector
     * @return similarity in [-1, 1]
     */
    public static float cosineSimilarity(float[] a, float[] b) {
        return VectorOps.cosineSimilarity(a, b);
    }

    /**
     * Euclidean (L2) distance between two float arrays.
     */
    public static float euclideanDistance(float[] a, float[] b) {
        return VectorOps.euclideanDistance(a, b);
    }

    /**
     * Z-score normalizes a numeric Series (SIMD-accelerated).
     *
     * @param s numeric Series
     * @return normalized Series
     */
    public static Series<Double> zScoreNormalize(Series<?> s) {
        return VectorOps.zScoreNormalize(s);
    }

    /**
     * Min–max normalizes a numeric Series to [0, 1] (SIMD-accelerated).
     *
     * @param s numeric Series
     * @return normalized Series
     */
    public static Series<Double> minMaxNormalize(Series<?> s) {
        return VectorOps.minMaxNormalize(s);
    }

    // -------------------------------------------------------------------------
    // Environment info
    // -------------------------------------------------------------------------

    /**
     * Prints library and runtime information to stdout — similar to running
     * {@code import pandas; pandas.__version__}.
     */
    public static void printInfo() {
        System.out.println("J-Panda v" + VERSION);
        System.out.println("Java " + System.getProperty("java.version")
                           + " (" + System.getProperty("java.vendor") + ")");
        System.out.println("Vector API species: " + VectorOps.SPECIES
                           + " (lane width: " + VectorOps.SPECIES.length() + " floats, "
                           + VectorOps.SPECIES.vectorBitSize() + " bits)");
    }

    // -------------------------------------------------------------------------
    // Demo / main
    // -------------------------------------------------------------------------

    public static void main(String[] args) {
        printInfo();
        System.out.println();

        // --- DataFrame creation ---
        DataFrame df = JPanda.dataFrame(new LinkedHashMap<>(Map.of(
            "name",   List.of("Alice", "Bob", "Carol", "Dave", "Eve"),
            "dept",   List.of("Eng", "Eng", "HR", "HR", "Eng"),
            "salary", List.of(95_000.0, 80_000.0, 70_000.0, 72_000.0, 110_000.0),
            "years",  List.of(5, 3, 7, 2, 9)
        )));

        System.out.println("=== DataFrame ===");
        System.out.println(df);

        System.out.println("\n=== describe() ===");
        System.out.println(df.describe());

        System.out.println("\n=== groupBy(dept).agg(salary, mean) ===");
        DataFrame grouped = df.groupBy("dept")
                              .agg("salary", GroupBy.AGG_MEAN, "avg_salary");
        System.out.println(grouped);

        System.out.println("\n=== filter(salary > 80_000) ===");
        Series<Boolean> mask = df.<Double>col("salary").mask(s -> s > 80_000.0);
        System.out.println(df.filter(mask));

        // --- SIMD Vector ops ---
        System.out.println("\n=== SIMD Vector API ===");
        float[] embedding1 = {0.1f, 0.5f, 0.3f, 0.9f, 0.2f};
        float[] embedding2 = {0.4f, 0.1f, 0.8f, 0.6f, 0.7f};
        System.out.printf("dot product:        %.4f%n", JPanda.dot(embedding1, embedding2));
        System.out.printf("cosine similarity:  %.4f%n", JPanda.cosineSimilarity(embedding1, embedding2));
        System.out.printf("euclidean distance: %.4f%n", JPanda.euclideanDistance(embedding1, embedding2));

        System.out.println("\n=== z-score normalization (salary) ===");
        Series<Double> normalized = JPanda.zScoreNormalize(df.col("salary"));
        System.out.println(normalized);
    }
}
