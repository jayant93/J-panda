package io.jpanda;

import java.util.*;
import java.util.function.*;
import java.util.stream.*;

/**
 * A one-dimensional labeled array capable of holding any data type.
 * Analogous to {@code pandas.Series}.
 *
 * <p>Null values are represented as Java {@code null} (equivalent to
 * pandas {@code NaN}/{@code pd.NA}).
 *
 * @param <T> the element type
 */
public final class Series<T> implements Iterable<T> {

    private final String name;
    private final Index index;
    private final Object[] data;   // stores T, nulls allowed
    private final DataType dtype;

    // -------------------------------------------------------------------------
    // Constructors / Factories
    // -------------------------------------------------------------------------

    private Series(String name, Index index, Object[] data, DataType dtype) {
        this.name  = name;
        this.index = index;
        this.data  = data;
        this.dtype = dtype;
    }

    /** Creates a Series from a list with a default RangeIndex. */
    @SuppressWarnings("unchecked")
    public static <T> Series<T> of(String name, List<T> values) {
        Object[] arr = values.toArray();
        return new Series<>(name, Index.range(arr.length), arr, inferDtype(arr));
    }

    /** Creates a Series from a list with an explicit index. */
    @SuppressWarnings("unchecked")
    public static <T> Series<T> of(String name, List<T> values, Index index) {
        if (values.size() != index.size())
            throw new IllegalArgumentException(
                "values.size()=" + values.size() + " != index.size()=" + index.size());
        Object[] arr = values.toArray();
        return new Series<>(name, index, arr, inferDtype(arr));
    }

    /** Finds the first non-null element and infers the DataType from its class. */
    private static DataType inferDtype(Object[] arr) {
        for (Object o : arr) if (o != null) return DataType.fromClass(o.getClass());
        return DataType.OBJECT;
    }

    /** Creates a Series from a primitive double array (FLOAT64). */
    public static Series<Double> ofDoubles(String name, double[] values) {
        Object[] arr = new Object[values.length];
        for (int i = 0; i < values.length; i++) arr[i] = values[i];
        return new Series<>(name, Index.range(values.length), arr, DataType.FLOAT64);
    }

    /** Creates a Series from a primitive int array (INT32). */
    public static Series<Integer> ofInts(String name, int[] values) {
        Object[] arr = new Object[values.length];
        for (int i = 0; i < values.length; i++) arr[i] = values[i];
        return new Series<>(name, Index.range(values.length), arr, DataType.INT32);
    }

    /** Creates a Series from a primitive long array (INT64). */
    public static Series<Long> ofLongs(String name, long[] values) {
        Object[] arr = new Object[values.length];
        for (int i = 0; i < values.length; i++) arr[i] = values[i];
        return new Series<>(name, Index.range(values.length), arr, DataType.INT64);
    }

    // -------------------------------------------------------------------------
    // Basic metadata
    // -------------------------------------------------------------------------

    public String name()      { return name; }
    public Index  index()     { return index; }
    public DataType dtype()   { return dtype; }
    public int size()         { return data.length; }
    public boolean isEmpty()  { return data.length == 0; }

    /** Returns the element at integer position {@code i}. */
    @SuppressWarnings("unchecked")
    public T iloc(int i) {
        if (i < 0) i = data.length + i;  // support negative indexing
        return (T) data[i];
    }

    /** Returns the element by label. */
    public T loc(Object label) {
        int pos = index.positionOf(label);
        if (pos < 0) throw new NoSuchElementException("Label not found: " + label);
        return iloc(pos);
    }

    // -------------------------------------------------------------------------
    // head / tail / slice
    // -------------------------------------------------------------------------

    public Series<T> head(int n) { return slice(0, Math.min(n, data.length)); }
    public Series<T> tail(int n) { return slice(Math.max(0, data.length - n), data.length); }

    public Series<T> slice(int start, int end) {
        Object[] sub = Arrays.copyOfRange(data, start, end);
        return new Series<>(name, index.slice(start, end), sub, dtype);
    }

    // -------------------------------------------------------------------------
    // Null handling
    // -------------------------------------------------------------------------

    /** Returns true if the element at position {@code i} is null (NaN/NA). */
    public boolean isNa(int i) { return data[i] == null; }

    /** Returns true if any element is null. */
    public boolean hasNa() {
        for (Object d : data) if (d == null) return true;
        return false;
    }

    /** Returns a Series with null values dropped. */
    public Series<T> dropNa() {
        List<T> vals = new ArrayList<>();
        List<Object> lbls = new ArrayList<>();
        for (int i = 0; i < data.length; i++) {
            if (data[i] != null) {
                vals.add(iloc(i));
                lbls.add(index.get(i));
            }
        }
        return Series.of(name, vals, Index.of(lbls));
    }

    /** Returns a Series with null values replaced by {@code fillValue}. */
    public Series<T> fillNa(T fillValue) {
        Object[] copy = Arrays.copyOf(data, data.length);
        for (int i = 0; i < copy.length; i++) {
            if (copy[i] == null) copy[i] = fillValue;
        }
        return new Series<>(name, index, copy, dtype);
    }

    // -------------------------------------------------------------------------
    // apply / map / filter
    // -------------------------------------------------------------------------

    /** Applies a function element-wise, returning a new Series of the same size. */
    @SuppressWarnings("unchecked")
    public <R> Series<R> apply(String newName, Function<T, R> fn) {
        Object[] result = new Object[data.length];
        for (int i = 0; i < data.length; i++) {
            result[i] = data[i] == null ? null : fn.apply((T) data[i]);
        }
        DataType newDtype = result.length > 0 && result[0] != null
                            ? DataType.fromClass(result[0].getClass())
                            : DataType.OBJECT;
        return new Series<>(newName, index, result, newDtype);
    }

    /** Returns a boolean Series (mask) from a predicate. */
    public Series<Boolean> mask(Predicate<T> predicate) {
        return apply(name + "_mask", v -> v != null && predicate.test(v));
    }

    /** Returns a Series containing only the elements where {@code boolMask} is true. */
    public Series<T> filter(Series<Boolean> boolMask) {
        if (boolMask.size() != size())
            throw new IllegalArgumentException("Mask size mismatch");
        List<T> vals = new ArrayList<>();
        List<Object> lbls = new ArrayList<>();
        for (int i = 0; i < data.length; i++) {
            Boolean flag = boolMask.iloc(i);
            if (Boolean.TRUE.equals(flag)) {
                vals.add(iloc(i));
                lbls.add(index.get(i));
            }
        }
        return Series.of(name, vals, Index.of(lbls));
    }

    // -------------------------------------------------------------------------
    // Sorting
    // -------------------------------------------------------------------------

    /** Returns a sorted Series (ascending by default). Nulls are placed last. */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public Series<T> sortValues(boolean ascending) {
        Integer[] positions = IntStream.range(0, data.length).boxed().toArray(Integer[]::new);
        Comparator<Integer> cmp = (a, b) -> {
            Object va = data[a], vb = data[b];
            if (va == null && vb == null) return 0;
            if (va == null) return 1;
            if (vb == null) return -1;
            int r = ((Comparable) va).compareTo(vb);
            return ascending ? r : -r;
        };
        Arrays.sort(positions, cmp);
        Object[] sorted = new Object[data.length];
        Object[] sortedLabels = new Object[data.length];
        for (int i = 0; i < positions.length; i++) {
            sorted[i] = data[positions[i]];
            sortedLabels[i] = index.get(positions[i]);
        }
        return new Series<>(name, Index.of(sortedLabels), sorted, dtype);
    }

    public Series<T> sortValues() { return sortValues(true); }

    // -------------------------------------------------------------------------
    // value_counts
    // -------------------------------------------------------------------------

    /**
     * Returns a new Series mapping each unique non-null value to its count,
     * sorted by count descending — equivalent to pandas {@code Series.value_counts()}.
     */
    public Series<Long> valueCounts() {
        LinkedHashMap<Object, Long> counts = new LinkedHashMap<>();
        for (Object d : data) {
            if (d != null) counts.merge(d, 1L, Long::sum);
        }
        List<Map.Entry<Object, Long>> entries = new ArrayList<>(counts.entrySet());
        entries.sort((a, b) -> Long.compare(b.getValue(), a.getValue()));
        List<Long> vals = new ArrayList<>(entries.size());
        List<Object> lbls = new ArrayList<>(entries.size());
        for (Map.Entry<Object, Long> e : entries) {
            lbls.add(e.getKey());
            vals.add(e.getValue());
        }
        return Series.of(name, vals, Index.of(lbls));
    }

    // -------------------------------------------------------------------------
    // Arithmetic (numeric Series only)
    // -------------------------------------------------------------------------

    private void requireNumeric(String op) {
        if (!dtype.isNumeric())
            throw new UnsupportedOperationException("'" + op + "' requires a numeric Series");
    }

    public Series<Double> add(Series<?> other) {
        requireNumeric("add"); other.requireNumeric("add");
        return zipDoubles(other, Double::sum, name + "+" + other.name);
    }

    public Series<Double> subtract(Series<?> other) {
        requireNumeric("subtract"); other.requireNumeric("subtract");
        return zipDoubles(other, (a, b) -> a - b, name + "-" + other.name);
    }

    public Series<Double> multiply(Series<?> other) {
        requireNumeric("multiply"); other.requireNumeric("multiply");
        return zipDoubles(other, (a, b) -> a * b, name + "*" + other.name);
    }

    public Series<Double> divide(Series<?> other) {
        requireNumeric("divide"); other.requireNumeric("divide");
        return zipDoubles(other, (a, b) -> b == 0 ? null : a / b, name + "/" + other.name);
    }

    /** Scalar add */
    public Series<Double> add(double scalar) {
        requireNumeric("add");
        return scalarOp(scalar, (v, s) -> v + s, name + "+" + scalar);
    }

    /** Scalar multiply */
    public Series<Double> multiply(double scalar) {
        requireNumeric("multiply");
        return scalarOp(scalar, (v, s) -> v * s, name + "*" + scalar);
    }

    private Series<Double> zipDoubles(Series<?> other,
                                       BiFunction<Double, Double, Double> fn,
                                       String newName) {
        if (size() != other.size())
            throw new IllegalArgumentException("Series size mismatch");
        Object[] result = new Object[data.length];
        for (int i = 0; i < data.length; i++) {
            Double a = toDouble(data[i]), b = toDouble(other.data[i]);
            result[i] = (a == null || b == null) ? null : fn.apply(a, b);
        }
        return new Series<>(newName, index, result, DataType.FLOAT64);
    }

    private Series<Double> scalarOp(double scalar,
                                     BiFunction<Double, Double, Double> fn,
                                     String newName) {
        Object[] result = new Object[data.length];
        for (int i = 0; i < data.length; i++) {
            Double v = toDouble(data[i]);
            result[i] = v == null ? null : fn.apply(v, scalar);
        }
        return new Series<>(newName, index, result, DataType.FLOAT64);
    }

    // -------------------------------------------------------------------------
    // Statistical aggregations
    // -------------------------------------------------------------------------

    public double sum() {
        requireNumeric("sum");
        double s = 0;
        for (Object d : data) { Double v = toDouble(d); if (v != null) s += v; }
        return s;
    }

    public double mean() {
        requireNumeric("mean");
        double s = 0; long cnt = 0;
        for (Object d : data) { Double v = toDouble(d); if (v != null) { s += v; cnt++; } }
        return cnt == 0 ? Double.NaN : s / cnt;
    }

    public double std() {
        requireNumeric("std");
        double mu = mean();
        double ss = 0; long cnt = 0;
        for (Object d : data) {
            Double v = toDouble(d);
            if (v != null) { ss += (v - mu) * (v - mu); cnt++; }
        }
        return cnt <= 1 ? Double.NaN : Math.sqrt(ss / (cnt - 1));
    }

    public double var() {
        requireNumeric("var");
        double std = std();
        return std * std;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    public T min() {
        T best = null;
        for (Object d : data) {
            if (d == null) continue;
            if (best == null || ((Comparable) d).compareTo(best) < 0) best = (T) d;
        }
        return best;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    public T max() {
        T best = null;
        for (Object d : data) {
            if (d == null) continue;
            if (best == null || ((Comparable) d).compareTo(best) > 0) best = (T) d;
        }
        return best;
    }

    public long count() {
        long cnt = 0;
        for (Object d : data) if (d != null) cnt++;
        return cnt;
    }

    public long countNull() { return (long) data.length - count(); }

    @SuppressWarnings({"unchecked", "rawtypes"})
    public double median() {
        requireNumeric("median");
        double[] vals = toDoubleArray();
        Arrays.sort(vals);
        int n = vals.length;
        return n == 0 ? Double.NaN
             : n % 2 == 1 ? vals[n / 2]
             : (vals[n / 2 - 1] + vals[n / 2]) / 2.0;
    }

    public double quantile(double q) {
        requireNumeric("quantile");
        if (q < 0 || q > 1) throw new IllegalArgumentException("q must be in [0,1]");
        double[] vals = toDoubleArray();
        Arrays.sort(vals);
        int n = vals.length;
        if (n == 0) return Double.NaN;
        double pos = q * (n - 1);
        int lo = (int) pos;
        double frac = pos - lo;
        return lo + 1 < n ? vals[lo] + frac * (vals[lo + 1] - vals[lo]) : vals[lo];
    }

    /**
     * Returns a summary Series with count, mean, std, min, 25%, 50%, 75%, max.
     * Analogous to {@code pandas.Series.describe()}.
     */
    public Series<Double> describe() {
        requireNumeric("describe");
        List<Double> vals = List.of(
            (double) count(), mean(), std(), (double) ((Number) min()).doubleValue(),
            quantile(0.25), quantile(0.50), quantile(0.75), (double) ((Number) max()).doubleValue()
        );
        Index idx = Index.of("count", "mean", "std", "min", "25%", "50%", "75%", "max");
        return Series.of(name, vals, idx);
    }

    // -------------------------------------------------------------------------
    // Type conversion
    // -------------------------------------------------------------------------

    /** Returns this Series as a primitive double[]. Nulls become NaN. */
    public double[] toDoubleArray() {
        double[] out = new double[data.length];
        for (int i = 0; i < data.length; i++) {
            Double v = toDouble(data[i]);
            out[i] = v == null ? Double.NaN : v;
        }
        return out;
    }

    /** Returns this Series as a primitive float[]. Nulls become NaN. */
    public float[] toFloatArray() {
        float[] out = new float[data.length];
        for (int i = 0; i < data.length; i++) {
            Double v = toDouble(data[i]);
            out[i] = v == null ? Float.NaN : v.floatValue();
        }
        return out;
    }

    /** Casts the Series to FLOAT64 — useful for ML feature preparation. */
    public Series<Double> asFloat64() {
        requireNumeric("asFloat64");
        Object[] result = new Object[data.length];
        for (int i = 0; i < data.length; i++) result[i] = toDouble(data[i]);
        return new Series<>(name, index, result, DataType.FLOAT64);
    }

    /** Returns a new Series with the given name. */
    public Series<T> rename(String newName) {
        return new Series<>(newName, index, data, dtype);
    }

    /** Returns a new Series with the given index. */
    public Series<T> reindex(Index newIndex) {
        return new Series<>(name, newIndex, data, dtype);
    }

    // -------------------------------------------------------------------------
    // Unique / duplicates
    // -------------------------------------------------------------------------

    public List<T> unique() {
        LinkedHashSet<Object> seen = new LinkedHashSet<>(Arrays.asList(data));
        List<T> result = new ArrayList<>(seen.size());
        for (Object o : seen) {
            @SuppressWarnings("unchecked") T t = (T) o;
            result.add(t);
        }
        return result;
    }

    public int nunique() {
        Set<Object> seen = new HashSet<>(Arrays.asList(data));
        seen.remove(null);
        return seen.size();
    }

    // -------------------------------------------------------------------------
    // Conversion to Java collections/streams
    // -------------------------------------------------------------------------

    public List<T> toList() {
        List<T> list = new ArrayList<>(data.length);
        for (Object d : data) { @SuppressWarnings("unchecked") T t = (T) d; list.add(t); }
        return list;
    }

    @SuppressWarnings("unchecked")
    public Stream<T> stream() {
        return Arrays.stream(data).map(d -> (T) d);
    }

    @Override
    @SuppressWarnings("unchecked")
    public Iterator<T> iterator() {
        return (Iterator<T>) Arrays.asList(data).iterator();
    }

    // -------------------------------------------------------------------------
    // toString / display
    // -------------------------------------------------------------------------

    @Override
    public String toString() {
        int printRows = Math.min(10, data.length);
        StringBuilder sb = new StringBuilder();
        int labelWidth = 0;
        for (int i = 0; i < printRows; i++) {
            String l = String.valueOf(index.get(i));
            if (l.length() > labelWidth) labelWidth = l.length();
        }
        for (int i = 0; i < printRows; i++) {
            sb.append(String.format("%-" + labelWidth + "s    %s%n",
                    index.get(i), data[i] == null ? "NaN" : data[i]));
        }
        if (data.length > 10) sb.append("... (").append(data.length).append(" rows total)\n");
        sb.append("Name: ").append(name).append(", dtype: ").append(dtype);
        return sb.toString();
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    /** Package-private raw access to underlying array (for DataFrame/GroupBy). */
    Object[] rawData() { return data; }

    private static Double toDouble(Object v) {
        if (v == null) return null;
        if (v instanceof Number n) return n.doubleValue();
        throw new UnsupportedOperationException("Cannot convert " + v.getClass() + " to double");
    }
}
