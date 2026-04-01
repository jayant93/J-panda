package io.jpanda;

import io.jpanda.io.CsvReader;
import io.jpanda.io.CsvWriter;
import org.junit.Before;
import org.junit.Test;
import static org.junit.Assert.*;

import java.io.IOException;
import java.util.*;

public class DataFrameTest {

    private DataFrame df;

    @Before
    public void setup() {
        df = DataFrame.of(new LinkedHashMap<>(Map.of(
            "name",   List.of("Alice", "Bob", "Carol", "Dave"),
            "dept",   List.of("Eng",   "Eng",  "HR",    "HR"),
            "salary", List.of(90_000.0, 80_000.0, 70_000.0, 72_000.0),
            "years",  List.of(5, 3, 7, 2)
        )));
    }

    @Test
    public void shape() {
        assertArrayEquals(new int[]{4, 4}, df.shape());
        assertEquals(4, df.nRows());
        assertEquals(4, df.nCols());
    }

    @Test
    public void columnAccess() {
        Series<Double> salary = df.col("salary");
        assertEquals(4, salary.size());
        assertEquals(90_000.0, salary.iloc(0), 1e-9);
    }

    @Test
    public void headAndTail() {
        assertEquals(2, df.head(2).nRows());
        assertEquals(2, df.tail(2).nRows());
        assertEquals("Carol", df.tail(2).<String>col("name").iloc(0));
    }

    @Test
    public void ilocRow() {
        Map<String, Object> row = df.ilocRow(0);
        assertEquals("Alice",    row.get("name"));
        assertEquals(90_000.0,   row.get("salary"));
    }

    @Test
    public void filter() {
        Series<Boolean> mask    = df.<Double>col("salary").mask(s -> s > 75_000.0);
        DataFrame       filtered = df.filter(mask);
        assertEquals(2, filtered.nRows());
        assertEquals(List.of("Alice", "Bob"), filtered.<String>col("name").toList());
    }

    @Test
    public void withColumnLambda() {
        DataFrame df2 = df.withColumn("bonus",
                row -> row.getDouble("salary") * 0.10);
        assertTrue(df2.hasColumn("bonus"));
        assertEquals(9_000.0, df2.<Double>col("bonus").iloc(0), 1.0);
    }

    @Test
    public void drop() {
        DataFrame df2 = df.drop("dept", "years");
        assertEquals(2, df2.nCols());
        assertTrue(df2.hasColumn("name"));
        assertTrue(df2.hasColumn("salary"));
    }

    @Test
    public void select() {
        DataFrame df2 = df.select("name", "salary");
        assertEquals(List.of("name", "salary"), df2.columnNames());
    }

    @Test
    public void sortValues() {
        DataFrame sorted = df.sortValues("salary", false);
        assertEquals(90_000.0, sorted.<Double>col("salary").iloc(0), 1e-9);
        assertEquals(70_000.0, sorted.<Double>col("salary").iloc(3), 1e-9);
    }

    @Test
    public void fillNa() {
        List<Object> withNulls = new ArrayList<>();
        withNulls.add(null); withNulls.add(2.0); withNulls.add(null);
        DataFrame dfNull = DataFrame.of(Map.of("v", withNulls));
        DataFrame filled = dfNull.fillNa(0.0);
        assertEquals(List.of(0.0, 2.0, 0.0), filled.col("v").toList());
    }

    @Test
    public void dropNa() {
        List<Object> withNulls = new ArrayList<>();
        withNulls.add(null); withNulls.add(2.0); withNulls.add(3.0);
        DataFrame dfNull = DataFrame.of(Map.of("v", withNulls));
        assertEquals(2, dfNull.dropNa().nRows());
    }

    @Test
    public void groupBySize() {
        DataFrame sizes = df.groupBy("dept").size();
        assertEquals(2, sizes.nRows()); // Eng, HR
    }

    @Test
    public void groupByMean() {
        DataFrame result = df.groupBy("dept")
                             .agg("salary", GroupBy.AGG_MEAN, "avg_salary");
        assertEquals(2, result.nRows());
        List<String> depts = result.<String>col("dept").toList();
        assertTrue(depts.contains("Eng"));
        assertTrue(depts.contains("HR"));
    }

    @Test
    public void groupByMultipleAggs() {
        DataFrame result = df.groupBy("dept").agg(
            GroupBy.AggSpec.of("salary", GroupBy.AGG_MEAN, "avg_sal"),
            GroupBy.AggSpec.of("salary", GroupBy.AGG_MAX,  "max_sal"),
            GroupBy.AggSpec.of("years",  GroupBy.AGG_SUM,  "total_yrs")
        );
        assertTrue(result.hasColumn("avg_sal"));
        assertTrue(result.hasColumn("max_sal"));
        assertTrue(result.hasColumn("total_yrs"));
    }

    @Test
    public void innerMerge() {
        DataFrame left  = DataFrame.of(Map.of(
            "id",   List.of(1, 2, 3),
            "name", List.of("A", "B", "C")
        ));
        DataFrame right = DataFrame.of(Map.of(
            "id",    List.of(2, 3, 4),
            "score", List.of(100, 200, 300)
        ));
        DataFrame merged = left.merge(right, "id", "inner");
        assertEquals(2, merged.nRows());
        assertEquals(List.of(2, 3), merged.<Integer>col("id").toList());
    }

    @Test
    public void leftMerge() {
        DataFrame left  = DataFrame.of(Map.of(
            "id",   List.of(1, 2, 3),
            "name", List.of("A", "B", "C")
        ));
        DataFrame right = DataFrame.of(Map.of(
            "id",    List.of(2, 3, 4),
            "score", List.of(100, 200, 300)
        ));
        DataFrame merged = left.merge(right, "id", "left");
        assertEquals(3, merged.nRows());
    }

    @Test
    public void concat() {
        DataFrame a = df.head(2);
        DataFrame b = df.tail(2);
        DataFrame c = DataFrame.concat(List.of(a, b));
        assertEquals(4, c.nRows());
    }

    @Test
    public void applyRows() {
        Series<Double> result = df.applyRows("sal_per_year",
            row -> row.getDouble("salary") / row.getDouble("years"));
        assertEquals(4, result.size());
        assertEquals(18_000.0, result.iloc(0), 1.0);
    }

    @Test
    public void toFeatureMatrix() {
        double[][] matrix = df.selectNumeric().toFeatureMatrix();
        assertEquals(4, matrix.length);
        assertEquals(2, matrix[0].length);  // salary + years
    }

    @Test
    public void toFloatBuffer() {
        float[] buf = df.selectNumeric().toFloatBuffer();
        assertEquals(4 * 2, buf.length);  // 4 rows × 2 numeric cols
    }

    @Test
    public void csvRoundTrip() throws IOException {
        CsvWriter writer = new CsvWriter();
        String    csv    = writer.writeToString(df);
        CsvReader reader = new CsvReader();
        DataFrame loaded = reader.readString(csv);
        assertEquals(df.nRows(), loaded.nRows());
        assertTrue(loaded.columnNames().containsAll(df.columnNames()));
    }

    @Test
    public void csvReadString() throws IOException {
        String    csv    = "id,score,label\n1,0.9,cat\n2,0.7,dog\n3,0.5,cat\n";
        DataFrame parsed = new CsvReader().readString(csv);
        assertEquals(3, parsed.nRows());
        assertEquals(List.of("id", "score", "label"), parsed.columnNames());
        assertEquals(DataType.INT32,   parsed.col("id").dtype());
        assertEquals(DataType.FLOAT64, parsed.col("score").dtype());
    }

    @Test
    public void fromRecords() {
        List<Map<String, Object>> records = List.of(
            Map.of("x", 1, "y", "a"),
            Map.of("x", 2, "y", "b")
        );
        DataFrame built = DataFrame.fromRecords(records);
        assertEquals(2, built.nRows());
        assertEquals(List.of(1, 2), built.<Integer>col("x").toList());
    }
}
