package io.jpanda;

import org.junit.Test;
import org.junit.Before;
import static org.junit.Assert.*;

import java.util.List;

public class SeriesTest {

    private static final double EPS = 1e-9;

    @Test
    public void createFromList() {
        Series<Integer> s = Series.of("ages", List.of(10, 20, 30));
        assertEquals(3, s.size());
        assertEquals("ages", s.name());
        assertEquals((Integer) 10, s.iloc(0));
        assertEquals((Integer) 30, s.iloc(2));
    }

    @Test
    public void createFromDoubleArray() {
        Series<Double> s = Series.ofDoubles("vals", new double[]{1.0, 2.0, 3.0});
        assertEquals(DataType.FLOAT64, s.dtype());
        assertEquals(3, s.size());
    }

    @Test
    public void negativeIndexing() {
        Series<Integer> s = Series.of("x", List.of(1, 2, 3, 4, 5));
        assertEquals((Integer) 5, s.iloc(-1));
        assertEquals((Integer) 4, s.iloc(-2));
    }

    @Test
    public void headAndTail() {
        Series<Integer> s = Series.of("x", List.of(1, 2, 3, 4, 5));
        assertEquals(List.of(1, 2, 3), s.head(3).toList());
        assertEquals(List.of(4, 5),    s.tail(2).toList());
    }

    @Test
    public void statistics() {
        Series<Double> s = Series.ofDoubles("s", new double[]{2, 4, 4, 4, 5, 5, 7, 9});
        assertEquals(5.0,  s.mean(), 1e-9);
        assertEquals(2.138089935299395, s.std(), 1e-9); // sample std (ddof=1), same as pandas default
        assertEquals(40.0, s.sum(),  1e-9);
        assertEquals(2.0,  s.min(), 1e-9);
        assertEquals(9.0,  s.max(), 1e-9);
        assertEquals(8L,   s.count());
    }

    @Test
    public void median() {
        Series<Double> odd  = Series.ofDoubles("o", new double[]{1, 3, 5});
        Series<Double> even = Series.ofDoubles("e", new double[]{1, 2, 3, 4});
        assertEquals(3.0, odd.median(),  1e-9);
        assertEquals(2.5, even.median(), 1e-9);
    }

    @Test
    public void quantile() {
        Series<Double> s = Series.ofDoubles("q", new double[]{0, 1, 2, 3, 4});
        assertEquals(0.0, s.quantile(0.0), 1e-9);
        assertEquals(4.0, s.quantile(1.0), 1e-9);
        assertEquals(2.0, s.quantile(0.5), 1e-9);
    }

    @Test
    public void nullHandling() {
        Series<Integer> s = Series.of("n", java.util.Arrays.asList(null, 1, null, 2, null));
        assertEquals(2,  s.count());
        assertEquals(3L, s.countNull());
        assertTrue(s.hasNa());
        assertEquals(List.of(1, 2), s.dropNa().toList());
        assertEquals(List.of(0, 1, 0, 2, 0), s.fillNa(0).toList());
    }

    @Test
    public void applyFn() {
        Series<Integer> s       = Series.of("x", List.of(1, 2, 3));
        Series<Integer> doubled = s.apply("doubled", v -> v * 2);
        assertEquals(List.of(2, 4, 6), doubled.toList());
    }

    @Test
    public void filter() {
        Series<Integer> s        = Series.of("x", List.of(1, 2, 3, 4, 5));
        Series<Boolean> mask     = s.mask(v -> v > 3);
        Series<Integer> filtered = s.filter(mask);
        assertEquals(List.of(4, 5), filtered.toList());
    }

    @Test
    public void sortValues() {
        Series<Integer> s   = Series.of("x", List.of(3, 1, 4, 1, 5, 9, 2));
        List<Integer> asc   = s.sortValues(true).toList();
        List<Integer> desc  = s.sortValues(false).toList();
        for (int i = 0; i < asc.size() - 1; i++)
            assertTrue(asc.get(i) <= asc.get(i + 1));
        for (int i = 0; i < desc.size() - 1; i++)
            assertTrue(desc.get(i) >= desc.get(i + 1));
    }

    @Test
    public void valueCounts() {
        Series<String> s  = Series.of("v", List.of("a", "b", "a", "c", "a", "b"));
        Series<Long>   vc = s.valueCounts();
        assertEquals((Long) 3L, vc.iloc(0)); // 'a'
        assertEquals((Long) 2L, vc.iloc(1)); // 'b'
        assertEquals((Long) 1L, vc.iloc(2)); // 'c'
    }

    @Test
    public void arithmeticOps() {
        Series<Integer> a = Series.of("a", List.of(1, 2, 3));
        Series<Integer> b = Series.of("b", List.of(4, 5, 6));
        assertEquals(List.of(5.0, 7.0, 9.0),    a.add(b).toList());
        assertEquals(List.of(4.0, 10.0, 18.0),  a.multiply(b).toList());
        assertEquals(List.of(3.0, 3.0, 3.0),    b.subtract(a).toList());
    }

    @Test
    public void unique() {
        Series<String> s = Series.of("s", List.of("x", "y", "x", "z", "y"));
        assertEquals(3, s.nunique());
        assertTrue(s.unique().containsAll(List.of("x", "y", "z")));
    }

    @Test
    public void rename() {
        Series<Integer> s = Series.of("old", List.of(1, 2, 3));
        assertEquals("new", s.rename("new").name());
    }

    @Test
    public void describe() {
        Series<Double> s = Series.ofDoubles("s", new double[]{1, 2, 3, 4, 5});
        Series<Double> d = s.describe();
        assertEquals(5.0, d.loc("count"), EPS);
        assertEquals(3.0, d.loc("mean"),  EPS);
        assertEquals(1.0, d.loc("min"),   EPS);
        assertEquals(5.0, d.loc("max"),   EPS);
    }
}
