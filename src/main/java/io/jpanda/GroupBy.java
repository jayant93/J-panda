package io.jpanda;

import java.util.*;
import java.util.function.*;
import java.util.stream.*;

/**
 * Represents a GroupBy operation on a {@link DataFrame}.
 *
 * <p>Analogous to the object returned by {@code pandas.DataFrame.groupby()}.
 *
 * <p>Usage:
 * <pre>{@code
 * DataFrame result = df.groupBy("department")
 *                      .agg("salary", GroupBy.AGG_MEAN, "avg_salary");
 * }</pre>
 */
public final class GroupBy {

    /** Built-in aggregation functions (numeric). */
    public static final String AGG_SUM   = "sum";
    public static final String AGG_MEAN  = "mean";
    public static final String AGG_MIN   = "min";
    public static final String AGG_MAX   = "max";
    public static final String AGG_COUNT = "count";
    public static final String AGG_STD   = "std";
    public static final String AGG_VAR   = "var";
    public static final String AGG_FIRST = "first";
    public static final String AGG_LAST  = "last";

    private final DataFrame source;
    private final List<String> byColumns;

    /** Maps a group key (list of key values) → list of row positions. */
    private final Map<List<Object>, List<Integer>> groups;

    GroupBy(DataFrame source, List<String> byColumns) {
        this.source    = source;
        this.byColumns = byColumns;
        this.groups    = buildGroups();
    }

    // -------------------------------------------------------------------------
    // Group discovery
    // -------------------------------------------------------------------------

    private Map<List<Object>, List<Integer>> buildGroups() {
        Map<List<Object>, List<Integer>> g = new LinkedHashMap<>();
        for (int i = 0; i < source.nRows(); i++) {
            List<Object> key = new ArrayList<>(byColumns.size());
            for (String col : byColumns) key.add(source.col(col).iloc(i));
            g.computeIfAbsent(key, k -> new ArrayList<>()).add(i);
        }
        return g;
    }

    /** Returns the number of distinct groups. */
    public int nGroups() { return groups.size(); }

    /** Returns an unmodifiable view of group keys → row positions. */
    public Map<List<Object>, List<Integer>> groups() {
        return Collections.unmodifiableMap(groups);
    }

    /**
     * Returns the sub-DataFrame for a given key value (single key column).
     *
     * @param keyValue the group key value
     */
    public DataFrame getGroup(Object keyValue) {
        return getGroup(List.of(keyValue));
    }

    /** Returns the sub-DataFrame for a composite key. */
    public DataFrame getGroup(List<Object> keyValues) {
        List<Integer> positions = groups.get(keyValues);
        if (positions == null) throw new NoSuchElementException("Group not found: " + keyValues);
        return source.takeRows(positions.stream().mapToInt(Integer::intValue).toArray());
    }

    /** Iterates over (key, sub-DataFrame) pairs. */
    public void forEach(BiConsumer<List<Object>, DataFrame> action) {
        groups.forEach((key, positions) -> {
            DataFrame sub = source.takeRows(positions.stream().mapToInt(Integer::intValue).toArray());
            action.accept(key, sub);
        });
    }

    // -------------------------------------------------------------------------
    // Aggregation
    // -------------------------------------------------------------------------

    /**
     * Applies a named aggregation to one column and returns a new DataFrame.
     *
     * <p>Supported aggFn: {@code "sum","mean","min","max","count","std","var","first","last"}.
     *
     * @param valueColumn the column to aggregate
     * @param aggFn       the aggregation function name
     * @param resultName  the name of the result column
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public DataFrame agg(String valueColumn, String aggFn, String resultName) {
        List<List<Object>> keyList  = new ArrayList<>(groups.keySet());
        int n = keyList.size();

        // Prepare key columns
        Map<String, List<?>> resultCols = new LinkedHashMap<>();
        for (int k = 0; k < byColumns.size(); k++) {
            int ki = k;
            List<Object> col = new ArrayList<>(n);
            for (List<Object> key : keyList) col.add(key.get(ki));
            resultCols.put(byColumns.get(k), col);
        }

        // Aggregate value column
        List<Object> aggVals = new ArrayList<>(n);
        Series<?> valueSeries = source.col(valueColumn);
        for (List<Object> key : keyList) {
            List<Integer> positions = groups.get(key);
            // extract sub-data
            List<Object> sub = new ArrayList<>(positions.size());
            for (int p : positions) sub.add(((Series<Object>) valueSeries).iloc(p));
            aggVals.add(aggregate(sub, aggFn, valueSeries.dtype()));
        }
        resultCols.put(resultName, aggVals);
        return DataFrame.of(resultCols);
    }

    /**
     * Applies multiple aggregations in one call.
     *
     * @param specs pairs of (valueColumn, aggFn, resultName)
     */
    public DataFrame agg(AggSpec... specs) {
        List<List<Object>> keyList = new ArrayList<>(groups.keySet());
        int n = keyList.size();

        Map<String, List<?>> resultCols = new LinkedHashMap<>();
        for (int k = 0; k < byColumns.size(); k++) {
            int ki = k;
            List<Object> col = new ArrayList<>(n);
            for (List<Object> key : keyList) col.add(key.get(ki));
            resultCols.put(byColumns.get(k), col);
        }
        for (AggSpec spec : specs) {
            List<Object> aggVals = new ArrayList<>(n);
            @SuppressWarnings({"unchecked", "rawtypes"})
            Series<?> valueSeries = source.col(spec.valueColumn);
            for (List<Object> key : keyList) {
                List<Integer> positions = groups.get(key);
                List<Object> sub = new ArrayList<>(positions.size());
                for (int p : positions) {
                    @SuppressWarnings({"unchecked", "rawtypes"})
                    Object v = ((Series<Object>) valueSeries).iloc(p);
                    sub.add(v);
                }
                aggVals.add(aggregate(sub, spec.aggFn, valueSeries.dtype()));
            }
            resultCols.put(spec.resultName != null ? spec.resultName
                                                   : spec.valueColumn + "_" + spec.aggFn,
                           aggVals);
        }
        return DataFrame.of(resultCols);
    }

    /**
     * Returns a count-per-group DataFrame.
     * Analogous to {@code df.groupby(by).size()}.
     */
    public DataFrame size() {
        List<List<Object>> keyList = new ArrayList<>(groups.keySet());
        int n = keyList.size();
        Map<String, List<?>> resultCols = new LinkedHashMap<>();
        for (int k = 0; k < byColumns.size(); k++) {
            int ki = k;
            List<Object> col = new ArrayList<>(n);
            for (List<Object> key : keyList) col.add(key.get(ki));
            resultCols.put(byColumns.get(k), col);
        }
        List<Long> counts = new ArrayList<>(n);
        for (List<Object> key : keyList) counts.add((long) groups.get(key).size());
        resultCols.put("count", counts);
        return DataFrame.of(resultCols);
    }

    // -------------------------------------------------------------------------
    // AggSpec record
    // -------------------------------------------------------------------------

    /**
     * Specification for a single aggregation step.
     */
    public record AggSpec(String valueColumn, String aggFn, String resultName) {
        public static AggSpec of(String col, String fn) { return new AggSpec(col, fn, col + "_" + fn); }
        public static AggSpec of(String col, String fn, String name) { return new AggSpec(col, fn, name); }
    }

    // -------------------------------------------------------------------------
    // Internal aggregation dispatcher
    // -------------------------------------------------------------------------

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static Object aggregate(List<Object> vals, String fn, DataType dtype) {
        return switch (fn.toLowerCase()) {
            case AGG_SUM   -> numericOp(vals, list -> list.stream()
                                .filter(Objects::nonNull)
                                .mapToDouble(v -> ((Number) v).doubleValue()).sum());
            case AGG_MEAN  -> numericOp(vals, list -> list.stream()
                                .filter(Objects::nonNull)
                                .mapToDouble(v -> ((Number) v).doubleValue()).average().orElse(Double.NaN));
            case AGG_MIN   -> vals.stream().filter(Objects::nonNull)
                                .map(v -> (Comparable) v)
                                .min(Comparator.naturalOrder()).orElse(null);
            case AGG_MAX   -> vals.stream().filter(Objects::nonNull)
                                .map(v -> (Comparable) v)
                                .max(Comparator.naturalOrder()).orElse(null);
            case AGG_COUNT -> (long) vals.stream().filter(Objects::nonNull).count();
            case AGG_STD   -> numericOp(vals, GroupBy::stdDev);
            case AGG_VAR   -> numericOp(vals, list -> { double s = stdDev(list); return s * s; });
            case AGG_FIRST -> vals.stream().filter(Objects::nonNull).findFirst().orElse(null);
            case AGG_LAST  -> {
                Object last = null;
                for (Object v : vals) if (v != null) last = v;
                yield last;
            }
            default -> throw new IllegalArgumentException("Unknown aggregation: " + fn);
        };
    }

    private static Double numericOp(List<Object> vals, Function<List<Object>, Double> fn) {
        return fn.apply(vals);
    }

    private static double stdDev(List<Object> vals) {
        DoubleSummaryStatistics stats = vals.stream()
            .filter(Objects::nonNull)
            .mapToDouble(v -> ((Number) v).doubleValue())
            .summaryStatistics();
        if (stats.getCount() <= 1) return Double.NaN;
        double mean = stats.getAverage();
        double ss = vals.stream().filter(Objects::nonNull)
            .mapToDouble(v -> ((Number) v).doubleValue() - mean)
            .map(d -> d * d).sum();
        return Math.sqrt(ss / (stats.getCount() - 1));
    }
}
