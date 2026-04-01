package io.jpanda.io;

import io.jpanda.DataFrame;
import io.jpanda.Series;

import java.io.*;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * CSV reader that produces a {@link DataFrame}.
 *
 * <p>Analogous to {@code pandas.read_csv()}.
 *
 * <h2>Features</h2>
 * <ul>
 *   <li>Configurable delimiter (default {@code ,})</li>
 *   <li>Optional header row (default: first row is header)</li>
 *   <li>Automatic type inference (int, long, double, boolean, string)</li>
 *   <li>Configurable NA values (default: {@code ""}, {@code "NA"}, {@code "NaN"}, {@code "null"}, {@code "NULL"})</li>
 *   <li>Quoted fields ({@code "value with, comma"})</li>
 *   <li>Configurable encoding</li>
 * </ul>
 */
public final class CsvReader {

    private char delimiter    = ',';
    private boolean header    = true;
    private int skipRows      = 0;
    private int nRows         = -1;   // -1 = all
    private Charset charset   = StandardCharsets.UTF_8;
    private boolean inferTypes = true;
    private Set<String> naValues = new HashSet<>(
            Arrays.asList("", "NA", "NaN", "nan", "null", "NULL", "N/A", "n/a"));

    // -------------------------------------------------------------------------
    // Builder-style configuration
    // -------------------------------------------------------------------------

    public CsvReader delimiter(char delimiter)    { this.delimiter  = delimiter; return this; }
    public CsvReader header(boolean header)       { this.header     = header;    return this; }
    public CsvReader skipRows(int n)              { this.skipRows   = n;         return this; }
    public CsvReader nRows(int n)                 { this.nRows      = n;         return this; }
    public CsvReader charset(Charset cs)          { this.charset    = cs;        return this; }
    public CsvReader inferTypes(boolean infer)    { this.inferTypes = infer;     return this; }
    public CsvReader naValues(String... vals)     {
        this.naValues = new HashSet<>(Arrays.asList(vals));
        return this;
    }

    // -------------------------------------------------------------------------
    // Read methods
    // -------------------------------------------------------------------------

    /** Reads a CSV file from a {@link Path}. */
    public DataFrame read(Path path) throws IOException {
        try (BufferedReader br = Files.newBufferedReader(path, charset)) {
            return parse(br);
        }
    }

    /** Reads a CSV file from a file path string. */
    public DataFrame read(String filePath) throws IOException {
        return read(Path.of(filePath));
    }

    /** Reads CSV from an {@link InputStream}. */
    public DataFrame read(InputStream is) throws IOException {
        try (BufferedReader br = new BufferedReader(new InputStreamReader(is, charset))) {
            return parse(br);
        }
    }

    /** Reads CSV from a string (useful for testing / inline data). */
    public DataFrame readString(String csvContent) throws IOException {
        try (BufferedReader br = new BufferedReader(new StringReader(csvContent))) {
            return parse(br);
        }
    }

    // -------------------------------------------------------------------------
    // Parsing
    // -------------------------------------------------------------------------

    private DataFrame parse(BufferedReader br) throws IOException {
        List<String[]> rawRows = new ArrayList<>();
        String line;
        int rowNum = 0;

        while ((line = br.readLine()) != null) {
            if (rowNum < skipRows) { rowNum++; continue; }
            if (nRows >= 0 && rawRows.size() >= nRows + (header ? 1 : 0)) break;
            rawRows.add(parseLine(line));
            rowNum++;
        }

        if (rawRows.isEmpty()) return DataFrame.of(new LinkedHashMap<>());

        String[] colNames;
        int dataStart;
        if (header) {
            colNames  = rawRows.get(0);
            dataStart = 1;
        } else {
            // Generate column names: col_0, col_1, …
            colNames = new String[rawRows.get(0).length];
            for (int i = 0; i < colNames.length; i++) colNames[i] = "col_" + i;
            dataStart = 0;
        }

        int nCols = colNames.length;
        // column-major storage
        List<List<Object>> colData = new ArrayList<>(nCols);
        for (int c = 0; c < nCols; c++) colData.add(new ArrayList<>());

        for (int r = dataStart; r < rawRows.size(); r++) {
            String[] row = rawRows.get(r);
            for (int c = 0; c < nCols; c++) {
                String raw = c < row.length ? row[c].strip() : "";
                colData.get(c).add(naValues.contains(raw) ? null : raw);
            }
        }

        // Type inference per column
        Map<String, List<?>> colMap = new LinkedHashMap<>();
        for (int c = 0; c < nCols; c++) {
            List<Object> raw = colData.get(c);
            colMap.put(colNames[c], inferTypes ? inferColumn(raw) : raw);
        }
        return DataFrame.of(colMap);
    }

    /** Parses a single CSV line respecting quoted fields. */
    private String[] parseLine(String line) {
        List<String> fields = new ArrayList<>();
        StringBuilder sb    = new StringBuilder();
        boolean inQuote     = false;

        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c == '"') {
                if (inQuote && i + 1 < line.length() && line.charAt(i + 1) == '"') {
                    sb.append('"'); i++;  // escaped quote
                } else {
                    inQuote = !inQuote;
                }
            } else if (c == delimiter && !inQuote) {
                fields.add(sb.toString());
                sb.setLength(0);
            } else {
                sb.append(c);
            }
        }
        fields.add(sb.toString());
        return fields.toArray(new String[0]);
    }

    /**
     * Attempts to parse a column of string values into the most specific type:
     * Integer → Long → Double → Boolean → String (fallback).
     */
    private List<?> inferColumn(List<Object> raw) {
        // Check if all non-null values are integers
        if (tryAll(raw, CsvReader::parseInt))  return convertAll(raw, CsvReader::parseInt);
        if (tryAll(raw, CsvReader::parseLong)) return convertAll(raw, CsvReader::parseLong);
        if (tryAll(raw, CsvReader::parseDouble)) return convertAll(raw, CsvReader::parseDouble);
        if (tryAll(raw, CsvReader::parseBool)) return convertAll(raw, CsvReader::parseBool);
        return raw;  // keep as String/null
    }

    @FunctionalInterface
    private interface TryParse { Object parse(String s) throws Exception; }

    private boolean tryAll(List<Object> col, TryParse fn) {
        for (Object o : col) {
            if (o == null) continue;
            try { fn.parse(o.toString()); }
            catch (Exception e) { return false; }
        }
        return true;
    }

    private List<Object> convertAll(List<Object> col, TryParse fn) {
        List<Object> out = new ArrayList<>(col.size());
        for (Object o : col) {
            try { out.add(o == null ? null : fn.parse(o.toString())); }
            catch (Exception e) { out.add(null); }
        }
        return out;
    }

    private static Integer parseInt(String s) { return Integer.parseInt(s); }
    private static Long    parseLong(String s) { return Long.parseLong(s); }
    private static Double  parseDouble(String s) {
        double d = Double.parseDouble(s);
        if (Double.isNaN(d) || Double.isInfinite(d)) throw new NumberFormatException();
        return d;
    }
    private static Boolean parseBool(String s) {
        if ("true".equalsIgnoreCase(s) || "false".equalsIgnoreCase(s)) return Boolean.parseBoolean(s);
        throw new NumberFormatException("not a boolean: " + s);
    }
}
