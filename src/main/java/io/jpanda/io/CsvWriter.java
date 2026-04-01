package io.jpanda.io;

import io.jpanda.DataFrame;
import io.jpanda.Series;

import java.io.*;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * CSV writer that serializes a {@link DataFrame} to CSV.
 *
 * <p>Analogous to {@code pandas.DataFrame.to_csv()}.
 *
 * <h2>Features</h2>
 * <ul>
 *   <li>Configurable delimiter (default {@code ,})</li>
 *   <li>Optional header row (default: true)</li>
 *   <li>Optional row index column (default: false)</li>
 *   <li>Configurable NA representation (default {@code ""})</li>
 *   <li>Automatic quoting of values that contain the delimiter or newlines</li>
 *   <li>Configurable encoding</li>
 * </ul>
 */
public final class CsvWriter {

    private char delimiter     = ',';
    private boolean writeHeader = true;
    private boolean writeIndex  = false;
    private String naRep        = "";
    private Charset charset     = StandardCharsets.UTF_8;

    // -------------------------------------------------------------------------
    // Builder-style configuration
    // -------------------------------------------------------------------------

    public CsvWriter delimiter(char delimiter)     { this.delimiter    = delimiter;    return this; }
    public CsvWriter writeHeader(boolean v)        { this.writeHeader  = v;            return this; }
    public CsvWriter writeIndex(boolean v)         { this.writeIndex   = v;            return this; }
    public CsvWriter naRep(String rep)             { this.naRep        = rep;          return this; }
    public CsvWriter charset(Charset cs)           { this.charset      = cs;           return this; }

    // -------------------------------------------------------------------------
    // Write methods
    // -------------------------------------------------------------------------

    /** Writes a DataFrame to a file specified by {@link Path}. */
    public void write(DataFrame df, Path path) throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(path, charset)) {
            writeTo(df, bw);
        }
    }

    /** Writes a DataFrame to a file specified by path string. */
    public void write(DataFrame df, String filePath) throws IOException {
        write(df, Path.of(filePath));
    }

    /** Writes a DataFrame to an {@link OutputStream}. */
    public void write(DataFrame df, OutputStream os) throws IOException {
        try (BufferedWriter bw = new BufferedWriter(new OutputStreamWriter(os, charset))) {
            writeTo(df, bw);
        }
    }

    /**
     * Serializes a DataFrame to a CSV string (useful for testing / in-memory use).
     */
    public String writeToString(DataFrame df) {
        StringWriter sw = new StringWriter();
        try (BufferedWriter bw = new BufferedWriter(sw)) {
            writeTo(df, bw);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return sw.toString();
    }

    // -------------------------------------------------------------------------
    // Core serialization
    // -------------------------------------------------------------------------

    private void writeTo(DataFrame df, BufferedWriter bw) throws IOException {
        List<String> cols = df.columnNames();

        // Header row
        if (writeHeader) {
            StringBuilder sb = new StringBuilder();
            if (writeIndex) sb.append(escape("")).append(delimiter);
            for (int c = 0; c < cols.size(); c++) {
                if (c > 0) sb.append(delimiter);
                sb.append(escape(cols.get(c)));
            }
            bw.write(sb.toString());
            bw.newLine();
        }

        // Data rows
        for (int r = 0; r < df.nRows(); r++) {
            StringBuilder sb = new StringBuilder();
            if (writeIndex) {
                sb.append(escape(String.valueOf(df.rowIndex().get(r))));
                sb.append(delimiter);
            }
            for (int c = 0; c < cols.size(); c++) {
                if (c > 0) sb.append(delimiter);
                Object val = df.<Object>col(cols.get(c)).iloc(r);
                sb.append(val == null ? naRep : escape(val.toString()));
            }
            bw.write(sb.toString());
            bw.newLine();
        }
    }

    /**
     * Quotes a field if it contains the delimiter, double-quotes, or newlines.
     * Internal double-quotes are escaped as {@code ""}.
     */
    private String escape(String value) {
        if (value == null) return naRep;
        boolean needsQuote = value.indexOf(delimiter) >= 0
                          || value.indexOf('"')       >= 0
                          || value.indexOf('\n')      >= 0
                          || value.indexOf('\r')      >= 0;
        if (!needsQuote) return value;
        return '"' + value.replace("\"", "\"\"") + '"';
    }
}
