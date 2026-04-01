package io.jpanda;

import java.util.*;
import java.util.function.*;
import java.util.stream.*;

/**
 * A two-dimensional, size-mutable, labeled data structure with columns
 * of potentially different data types.
 *
 * <p>Analogous to {@code pandas.DataFrame}.
 *
 * <p>Internally columns are stored in a {@link LinkedHashMap} so insertion
 * order is preserved — exactly like pandas column order semantics.
 */
public final class DataFrame {

    private final Index rowIndex;
    /** Column name → Series. Insertion order preserved. */
    private final LinkedHashMap<String, Series<?>> columns;

    // -------------------------------------------------------------------------
    // Constructors / Factories
    // -------------------------------------------------------------------------

    private DataFrame(Index rowIndex, LinkedHashMap<String, Series<?>> columns) {
        this.rowIndex = rowIndex;
        this.columns  = columns;
    }

    /**
     * Creates a DataFrame from a map of column-name → list of values.
     * All lists must have the same length.
     *
     * <pre>{@code
     * DataFrame df = DataFrame.of(Map.of(
     *     "name", List.of("Alice","Bob"),
     *     "age",  List.of(30, 25)
     * ));
     * }</pre>
     */
    public static DataFrame of(Map<String, List<?>> columnData) {
        if (columnData.isEmpty()) return new DataFrame(Index.range(0), new LinkedHashMap<>());
        int nRows = -1;
        for (Map.Entry<String, List<?>> e : columnData.entrySet()) {
            int sz = e.getValue().size();
            if (nRows < 0) nRows = sz;
            else if (nRows != sz) throw new IllegalArgumentException(
                "Column '" + e.getKey() + "' has " + sz + " rows, expected " + nRows);
        }
        Index rowIdx = Index.range(nRows);
        LinkedHashMap<String, Series<?>> cols = new LinkedHashMap<>();
        for (Map.Entry<String, List<?>> e : columnData.entrySet()) {
            @SuppressWarnings({"unchecked", "rawtypes"})
            Series<?> s = Series.of(e.getKey(), (List) e.getValue(), rowIdx);
            cols.put(e.getKey(), s);
        }
        return new DataFrame(rowIdx, cols);
    }

    /** Creates a DataFrame from a list of Series. All must share the same index. */
    public static DataFrame fromSeries(List<Series<?>> seriesList) {
        if (seriesList.isEmpty()) return new DataFrame(Index.range(0), new LinkedHashMap<>());
        Index rowIdx = seriesList.get(0).index();
        LinkedHashMap<String, Series<?>> cols = new LinkedHashMap<>();
        for (Series<?> s : seriesList) {
            if (s.size() != rowIdx.size())
                throw new IllegalArgumentException("Series '" + s.name() + "' size mismatch");
            cols.put(s.name(), s);
        }
        return new DataFrame(rowIdx, cols);
    }

    /** Creates a DataFrame from a list of row-maps (like JSON records). */
    public static DataFrame fromRecords(List<Map<String, Object>> records) {
        if (records.isEmpty()) return new DataFrame(Index.range(0), new LinkedHashMap<>());
        Set<String> colNames = records.get(0).keySet();
        Map<String, List<?>> colData = new LinkedHashMap<>();
        for (String col : colNames) {
            List<Object> vals = new ArrayList<>(records.size());
            for (Map<String, Object> row : records) vals.add(row.get(col));
            colData.put(col, vals);
        }
        return of(colData);
    }

    // -------------------------------------------------------------------------
    // Shape and metadata
    // -------------------------------------------------------------------------

    /** Returns (nRows, nCols) as an int[2]. */
    public int[] shape()     { return new int[]{rowIndex.size(), columns.size()}; }
    public int nRows()       { return rowIndex.size(); }
    public int nCols()       { return columns.size(); }
    public Index rowIndex()  { return rowIndex; }
    public List<String> columnNames() { return new ArrayList<>(columns.keySet()); }

    public boolean hasColumn(String name) { return columns.containsKey(name); }

    // -------------------------------------------------------------------------
    // Column access / assignment
    // -------------------------------------------------------------------------

    /**
     * Returns the column Series by name.
     * Analogous to {@code df["col"]} or {@code df.col}.
     */
    @SuppressWarnings("unchecked")
    public <T> Series<T> col(String name) {
        Series<?> s = columns.get(name);
        if (s == null) throw new NoSuchElementException("Column not found: " + name);
        return (Series<T>) s;
    }

    /**
     * Adds or replaces a column. The Series must have the same number of rows.
     * Returns a new DataFrame (immutable style).
     */
    public DataFrame withColumn(String name, Series<?> series) {
        if (series.size() != nRows() && nRows() > 0)
            throw new IllegalArgumentException(
                "Series size " + series.size() + " != DataFrame rows " + nRows());
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>(columns);
        newCols.put(name, series);
        return new DataFrame(rowIndex, newCols);
    }

    /**
     * Returns a new DataFrame with a computed column (lambda → Series).
     * Equivalent to {@code df["new_col"] = df.apply(fn, axis=1)}.
     */
    public DataFrame withColumn(String name, Function<RowView, Object> rowFn) {
        Object[] vals = new Object[nRows()];
        for (int i = 0; i < nRows(); i++) vals[i] = rowFn.apply(new RowView(this, i));
        DataType dt = vals.length > 0 && vals[0] != null
                      ? DataType.fromClass(vals[0].getClass()) : DataType.OBJECT;
        List<Object> list = Arrays.asList(vals);
        @SuppressWarnings({"unchecked", "rawtypes"})
        Series<?> s = Series.of(name, (List) list, rowIndex);
        return withColumn(name, s);
    }

    /** Returns a new DataFrame without the specified columns. */
    public DataFrame drop(String... colNames) {
        Set<String> toDrop = new HashSet<>(Arrays.asList(colNames));
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) {
            if (!toDrop.contains(e.getKey())) newCols.put(e.getKey(), e.getValue());
        }
        return new DataFrame(rowIndex, newCols);
    }

    /** Returns a new DataFrame containing only the given columns. */
    public DataFrame select(String... colNames) {
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();
        for (String c : colNames) {
            if (!columns.containsKey(c)) throw new NoSuchElementException("Column not found: " + c);
            newCols.put(c, columns.get(c));
        }
        return new DataFrame(rowIndex, newCols);
    }

    // -------------------------------------------------------------------------
    // Row selection: head / tail / iloc / loc / filter
    // -------------------------------------------------------------------------

    public DataFrame head(int n)  { return ilocRows(0, Math.min(n, nRows())); }
    public DataFrame tail(int n)  { return ilocRows(Math.max(0, nRows() - n), nRows()); }

    /** Selects rows by integer-position range [start, end). */
    public DataFrame ilocRows(int start, int end) {
        Index newRowIdx = rowIndex.slice(start, end);
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) {
            newCols.put(e.getKey(), e.getValue().slice(start, end));
        }
        return new DataFrame(newRowIdx, newCols);
    }

    /** Selects a single row as a map of column → value. */
    public Map<String, Object> ilocRow(int pos) {
        Map<String, Object> row = new LinkedHashMap<>();
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) {
            row.put(e.getKey(), e.getValue().iloc(pos));
        }
        return row;
    }

    /** Selects a single row by label. */
    public Map<String, Object> locRow(Object label) {
        int pos = rowIndex.positionOf(label);
        if (pos < 0) throw new NoSuchElementException("Row label not found: " + label);
        return ilocRow(pos);
    }

    /**
     * Boolean-mask row filter. The mask must be a boolean Series of length nRows().
     * Equivalent to {@code df[df["col"] > 5]}.
     */
    public DataFrame filter(Series<Boolean> mask) {
        if (mask.size() != nRows())
            throw new IllegalArgumentException("Mask size mismatch");
        List<Integer> keep = new ArrayList<>();
        for (int i = 0; i < nRows(); i++) {
            Boolean v = mask.iloc(i);
            if (Boolean.TRUE.equals(v)) keep.add(i);
        }
        int[] pos = keep.stream().mapToInt(Integer::intValue).toArray();
        return takeRows(pos);
    }

    /** Selects rows at given integer positions. */
    public DataFrame takeRows(int[] positions) {
        Index newRowIdx = rowIndex.take(positions);
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) {
            List<Object> vals = new ArrayList<>(positions.length);
            for (int p : positions) {
                @SuppressWarnings("unchecked")
                Object v = ((Series<Object>) e.getValue()).iloc(p);
                vals.add(v);
            }
            @SuppressWarnings({"unchecked", "rawtypes"})
            Series<?> s = Series.of(e.getKey(), (List) vals, newRowIdx);
            newCols.put(e.getKey(), s);
        }
        return new DataFrame(newRowIdx, newCols);
    }

    // -------------------------------------------------------------------------
    // Null handling
    // -------------------------------------------------------------------------

    /** Drops rows that contain at least one null value. */
    public DataFrame dropNa() {
        List<Integer> keep = new ArrayList<>();
        outer: for (int i = 0; i < nRows(); i++) {
            for (Series<?> s : columns.values()) {
                if (s.isNa(i)) continue outer;
            }
            keep.add(i);
        }
        return takeRows(keep.stream().mapToInt(Integer::intValue).toArray());
    }

    /** Fills null values in every numeric column with {@code fillValue}. */
    public DataFrame fillNa(double fillValue) {
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) {
            Series<?> s = e.getValue();
            @SuppressWarnings({"unchecked", "rawtypes"})
            Series<?> filled = s.dtype().isNumeric()
                               ? ((Series) s).fillNa(fillValue)
                               : s;
            newCols.put(e.getKey(), filled);
        }
        return new DataFrame(rowIndex, newCols);
    }

    // -------------------------------------------------------------------------
    // Sorting
    // -------------------------------------------------------------------------

    /** Returns a new DataFrame sorted by the given column. */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public DataFrame sortValues(String byColumn, boolean ascending) {
        Series<?> keySeries = col(byColumn);
        Integer[] positions = IntStream.range(0, nRows()).boxed().toArray(Integer[]::new);
        Comparator<Integer> cmp = (a, b) -> {
            Object va = keySeries.iloc(a), vb = keySeries.iloc(b);
            if (va == null && vb == null) return 0;
            if (va == null) return 1;
            if (vb == null) return -1;
            int r = ((Comparable) va).compareTo(vb);
            return ascending ? r : -r;
        };
        Arrays.sort(positions, cmp);
        return takeRows(Arrays.stream(positions).mapToInt(Integer::intValue).toArray());
    }

    public DataFrame sortValues(String byColumn) { return sortValues(byColumn, true); }

    // -------------------------------------------------------------------------
    // Aggregations / describe / info
    // -------------------------------------------------------------------------

    /**
     * Returns a descriptive statistics DataFrame (count, mean, std, min, 25%, 50%, 75%, max)
     * for all numeric columns — analogous to {@code df.describe()}.
     */
    public DataFrame describe() {
        Map<String, List<?>> result = new LinkedHashMap<>();
        List<String> stats = List.of("count","mean","std","min","25%","50%","75%","max");
        result.put("stat", new ArrayList<>(stats));
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) {
            if (!e.getValue().dtype().isNumeric()) continue;
            @SuppressWarnings({"unchecked", "rawtypes"})
            Series<Double> desc = ((Series) e.getValue()).describe();
            result.put(e.getKey(), desc.toList());
        }
        return DataFrame.of(result);
    }

    /**
     * Prints schema information (column names, dtypes, non-null counts)
     * to stdout — analogous to {@code df.info()}.
     */
    public void info() {
        System.out.println("<class 'io.jpanda.DataFrame'>");
        System.out.printf("RangeIndex: %d entries%n", nRows());
        System.out.printf("Data columns (total %d columns):%n", nCols());
        System.out.printf(" %-4s %-20s %-12s %s%n", "#", "Column", "Non-Null Count", "Dtype");
        System.out.println(" " + "-".repeat(50));
        int i = 0;
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) {
            System.out.printf(" %-4d %-20s %-12d %s%n",
                i++, e.getKey(), e.getValue().count(), e.getValue().dtype());
        }
        System.out.printf("dtypes: %s%n", dtypeSummary());
        System.out.printf("memory usage: ~%d bytes%n", estimateMemory());
    }

    // -------------------------------------------------------------------------
    // GroupBy
    // -------------------------------------------------------------------------

    /** Returns a GroupBy object keyed by one column. */
    public GroupBy groupBy(String... byColumns) {
        return new GroupBy(this, Arrays.asList(byColumns));
    }

    // -------------------------------------------------------------------------
    // merge / join / concat
    // -------------------------------------------------------------------------

    /**
     * Inner-joins two DataFrames on a shared key column.
     * Equivalent to {@code pd.merge(left, right, on=key, how='inner')}.
     */
    public DataFrame merge(DataFrame right, String onColumn) {
        return merge(right, onColumn, "inner");
    }

    /**
     * Merges two DataFrames on a shared key column.
     * Supported how values: {@code "inner"}, {@code "left"}, {@code "right"}, {@code "outer"}.
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public DataFrame merge(DataFrame right, String onColumn, String how) {
        Series leftKey  = this.col(onColumn);
        Series rightKey = right.col(onColumn);

        // Build right-side lookup: key -> list of row positions
        Map<Object, List<Integer>> rightMap = new LinkedHashMap<>();
        for (int i = 0; i < right.nRows(); i++) {
            Object k = rightKey.iloc(i);
            rightMap.computeIfAbsent(k, x -> new ArrayList<>()).add(i);
        }

        List<Integer> leftPositions  = new ArrayList<>();
        List<Integer> rightPositions = new ArrayList<>();

        for (int i = 0; i < this.nRows(); i++) {
            Object k = leftKey.iloc(i);
            List<Integer> matches = rightMap.getOrDefault(k, Collections.emptyList());
            if (!matches.isEmpty()) {
                for (int j : matches) { leftPositions.add(i); rightPositions.add(j); }
            } else if ("left".equals(how) || "outer".equals(how)) {
                leftPositions.add(i); rightPositions.add(-1);
            }
        }

        if ("right".equals(how) || "outer".equals(how)) {
            Set<Integer> usedRight = new HashSet<>(rightPositions);
            for (int j = 0; j < right.nRows(); j++) {
                if (!usedRight.contains(j)) { leftPositions.add(-1); rightPositions.add(j); }
            }
        }

        int n = leftPositions.size();
        Index newRowIdx = Index.range(n);
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();

        // Add left columns
        for (Map.Entry<String, Series<?>> e : this.columns.entrySet()) {
            List<Object> vals = new ArrayList<>(n);
            for (int li : leftPositions) vals.add(li < 0 ? null : ((Series<Object>) e.getValue()).iloc(li));
            newCols.put(e.getKey(), Series.of(e.getKey(), (List) vals, newRowIdx));
        }
        // Add right columns (skip key — already in left)
        for (Map.Entry<String, Series<?>> e : right.columns.entrySet()) {
            if (e.getKey().equals(onColumn)) continue;
            String colName = this.columns.containsKey(e.getKey())
                             ? e.getKey() + "_right" : e.getKey();
            List<Object> vals = new ArrayList<>(n);
            for (int ri : rightPositions) vals.add(ri < 0 ? null : ((Series<Object>) e.getValue()).iloc(ri));
            newCols.put(colName, Series.of(colName, (List) vals, newRowIdx));
        }
        return new DataFrame(newRowIdx, newCols);
    }

    /**
     * Concatenates DataFrames vertically (axis=0).
     * Columns must match; a union is taken if they differ.
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public static DataFrame concat(List<DataFrame> frames) {
        if (frames.isEmpty()) return new DataFrame(Index.range(0), new LinkedHashMap<>());
        // Collect all column names in union order
        LinkedHashSet<String> allCols = new LinkedHashSet<>();
        for (DataFrame df : frames) allCols.addAll(df.columnNames());

        int totalRows = frames.stream().mapToInt(DataFrame::nRows).sum();
        Index newRowIdx = Index.range(totalRows);
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();

        for (String col : allCols) {
            List<Object> vals = new ArrayList<>(totalRows);
            for (DataFrame df : frames) {
                if (df.hasColumn(col)) {
                    Series<?> s = df.col(col);
                    for (int i = 0; i < s.size(); i++) vals.add(((Series<Object>) s).iloc(i));
                } else {
                    for (int i = 0; i < df.nRows(); i++) vals.add(null);
                }
            }
            newCols.put(col, Series.of(col, (List) vals, newRowIdx));
        }
        return new DataFrame(newRowIdx, newCols);
    }

    // -------------------------------------------------------------------------
    // Apply (row-wise)
    // -------------------------------------------------------------------------

    /**
     * Applies a function to each row and returns the results as a Series.
     * Equivalent to {@code df.apply(fn, axis=1)}.
     */
    public <R> Series<R> applyRows(String name, Function<RowView, R> fn) {
        List<R> result = new ArrayList<>(nRows());
        for (int i = 0; i < nRows(); i++) result.add(fn.apply(new RowView(this, i)));
        return Series.of(name, result, rowIndex);
    }

    // -------------------------------------------------------------------------
    // Data type operations
    // -------------------------------------------------------------------------

    /** Returns a map of column name → dtype. */
    public Map<String, DataType> dtypes() {
        Map<String, DataType> m = new LinkedHashMap<>();
        for (Map.Entry<String, Series<?>> e : columns.entrySet()) m.put(e.getKey(), e.getValue().dtype());
        return m;
    }

    /** Returns a DataFrame containing only numeric columns. */
    public DataFrame selectNumeric() {
        LinkedHashMap<String, Series<?>> newCols = new LinkedHashMap<>();
        for (Map.Entry<String, Series<?>> e : columns.entrySet())
            if (e.getValue().dtype().isNumeric()) newCols.put(e.getKey(), e.getValue());
        return new DataFrame(rowIndex, newCols);
    }

    /**
     * Returns the numeric columns as a 2-D double[][] feature matrix
     * (rows × numeric-columns), ready for ML model input.
     */
    public double[][] toFeatureMatrix() {
        List<Series<?>> numericCols = columns.values().stream()
                .filter(s -> s.dtype().isNumeric())
                .collect(Collectors.toList());
        double[][] matrix = new double[nRows()][numericCols.size()];
        for (int col = 0; col < numericCols.size(); col++) {
            double[] arr = numericCols.get(col).toDoubleArray();
            for (int row = 0; row < nRows(); row++) matrix[row][col] = arr[row];
        }
        return matrix;
    }

    /**
     * Returns the numeric columns as a flat float[] in row-major order,
     * suitable for direct use with the Java Vector API or native ML libraries.
     */
    public float[] toFloatBuffer() {
        List<Series<?>> numericCols = columns.values().stream()
                .filter(s -> s.dtype().isNumeric())
                .collect(Collectors.toList());
        int nCols = numericCols.size();
        float[] buf = new float[nRows() * nCols];
        for (int c = 0; c < nCols; c++) {
            float[] col = numericCols.get(c).toFloatArray();
            for (int r = 0; r < nRows(); r++) buf[r * nCols + c] = col[r];
        }
        return buf;
    }

    // -------------------------------------------------------------------------
    // toString / display
    // -------------------------------------------------------------------------

    @Override
    public String toString() {
        if (nRows() == 0 || nCols() == 0) return "Empty DataFrame";
        int printRows = Math.min(10, nRows());
        List<String> cols = columnNames();
        int[] widths = new int[cols.size() + 1]; // +1 for index col

        // compute widths
        widths[0] = String.valueOf(rowIndex.get(printRows - 1)).length();
        for (int c = 0; c < cols.size(); c++) {
            widths[c + 1] = cols.get(c).length();
            for (int r = 0; r < printRows; r++) {
                Object v = columns.get(cols.get(c)).iloc(r);
                int w = (v == null ? "NaN" : v.toString()).length();
                if (w > widths[c + 1]) widths[c + 1] = w;
            }
        }

        StringBuilder sb = new StringBuilder();
        // Header
        sb.append(String.format("%-" + widths[0] + "s", ""));
        for (int c = 0; c < cols.size(); c++)
            sb.append("  ").append(String.format("%" + widths[c + 1] + "s", cols.get(c)));
        sb.append('\n');

        // Rows
        for (int r = 0; r < printRows; r++) {
            sb.append(String.format("%-" + widths[0] + "s", rowIndex.get(r)));
            for (int c = 0; c < cols.size(); c++) {
                Object v = columns.get(cols.get(c)).iloc(r);
                sb.append("  ").append(String.format("%" + widths[c + 1] + "s",
                        v == null ? "NaN" : v));
            }
            sb.append('\n');
        }

        if (nRows() > 10)
            sb.append("... (").append(nRows()).append(" rows × ").append(nCols()).append(" cols)");
        return sb.toString();
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    private String dtypeSummary() {
        Map<DataType, Long> cnt = columns.values().stream()
                .collect(Collectors.groupingBy(Series::dtype, Collectors.counting()));
        return cnt.entrySet().stream()
                .map(e -> e.getKey() + "(" + e.getValue() + ")")
                .collect(Collectors.joining(", "));
    }

    private long estimateMemory() {
        long bytes = 0;
        for (Series<?> s : columns.values()) bytes += (long) s.size() * 8; // rough
        return bytes;
    }

    /**
     * A read-only view of a single DataFrame row, keyed by column name.
     * Passed to row-wise {@code apply} lambdas.
     */
    public static final class RowView {
        private final DataFrame df;
        private final int pos;

        RowView(DataFrame df, int pos) { this.df = df; this.pos = pos; }

        @SuppressWarnings("unchecked")
        public <T> T get(String col) {
            return (T) df.col(col).iloc(pos);
        }

        public double getDouble(String col) {
            Object v = get(col);
            return v instanceof Number n ? n.doubleValue() : Double.NaN;
        }

        public String getString(String col) {
            Object v = get(col);
            return v == null ? null : v.toString();
        }
    }
}
