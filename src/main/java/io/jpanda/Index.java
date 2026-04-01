package io.jpanda;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

/**
 * An ordered index of labels for a Series or DataFrame axis.
 * Labels can be any Object (Integer, Long, String, etc.).
 * Provides O(1) label-to-position lookup via an internal HashMap.
 *
 * <p>Analogous to {@code pandas.Index}.
 */
public final class Index implements Iterable<Object> {

    private final List<Object> labels;
    /** Reverse-map for O(1) get() calls. Built lazily. */
    private Map<Object, Integer> labelToPos;

    private Index(List<Object> labels) {
        this.labels = Collections.unmodifiableList(new ArrayList<>(labels));
    }

    // -------------------------------------------------------------------------
    // Factories
    // -------------------------------------------------------------------------

    /** Creates a default RangeIndex of size {@code n} starting at 0 (0,1,...,n-1). */
    public static Index range(int n) {
        List<Object> l = new ArrayList<>(n);
        for (int i = 0; i < n; i++) l.add(i);
        return new Index(l);
    }

    /** Creates an Index from an explicit list of labels. */
    public static Index of(List<?> labels) {
        return new Index(new ArrayList<>(labels));
    }

    /** Creates an Index from a varargs array of labels. */
    public static Index of(Object... labels) {
        List<Object> l = new ArrayList<>(labels.length);
        for (Object lb : labels) l.add(lb);
        return new Index(l);
    }

    // -------------------------------------------------------------------------
    // Core API
    // -------------------------------------------------------------------------

    /** Returns the number of labels. */
    public int size() { return labels.size(); }

    /** Returns the label at position {@code i}. */
    public Object get(int i) { return labels.get(i); }

    /**
     * Returns the integer position of {@code label}, or -1 if not found.
     * The reverse-map is built on first call and cached.
     */
    public int positionOf(Object label) {
        if (labelToPos == null) {
            labelToPos = new HashMap<>(labels.size() * 2);
            for (int i = 0; i < labels.size(); i++) {
                labelToPos.put(labels.get(i), i);
            }
        }
        return labelToPos.getOrDefault(label, -1);
    }

    /** Returns true if the index contains {@code label}. */
    public boolean contains(Object label) { return positionOf(label) >= 0; }

    /** Returns an immutable list of all labels. */
    public List<Object> toList() { return labels; }

    /**
     * Returns a new Index containing only the labels at the given positions.
     *
     * @param positions integer positions to keep
     */
    public Index take(int[] positions) {
        List<Object> l = new ArrayList<>(positions.length);
        for (int p : positions) l.add(labels.get(p));
        return new Index(l);
    }

    /** Returns a new Index that is the concatenation of this and {@code other}. */
    public Index append(Index other) {
        List<Object> l = new ArrayList<>(this.labels);
        l.addAll(other.labels);
        return new Index(l);
    }

    /**
     * Returns a subset Index from position {@code start} (inclusive)
     * to {@code end} (exclusive).
     */
    public Index slice(int start, int end) {
        return new Index(labels.subList(start, end));
    }

    /** Returns an int array of all positions (0-based). */
    public int[] positions() {
        return IntStream.range(0, labels.size()).toArray();
    }

    // -------------------------------------------------------------------------
    // Object overrides
    // -------------------------------------------------------------------------

    @Override
    public Iterator<Object> iterator() { return labels.iterator(); }

    @Override
    public String toString() { return "Index" + labels; }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof Index other)) return false;
        return labels.equals(other.labels);
    }

    @Override
    public int hashCode() { return labels.hashCode(); }
}
