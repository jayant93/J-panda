package io.jpanda;

/**
 * Enum representing the data types a Series column can hold,
 * mirroring pandas dtype categories.
 */
public enum DataType {
    /** 32-bit integer */
    INT32,
    /** 64-bit integer */
    INT64,
    /** 32-bit floating point */
    FLOAT32,
    /** 64-bit floating point */
    FLOAT64,
    /** Boolean */
    BOOLEAN,
    /** String / object category */
    STRING,
    /** Generic object (fallback) */
    OBJECT;

    /** Returns true if this dtype is any numeric type. */
    public boolean isNumeric() {
        return this == INT32 || this == INT64 || this == FLOAT32 || this == FLOAT64;
    }

    /** Returns true if this dtype is a floating-point type. */
    public boolean isFloating() {
        return this == FLOAT32 || this == FLOAT64;
    }

    /** Returns true if this dtype is an integer type. */
    public boolean isInteger() {
        return this == INT32 || this == INT64;
    }

    /**
     * Infers the DataType from a Java class.
     *
     * @param clazz the class to inspect
     * @return the best-matching DataType
     */
    public static DataType fromClass(Class<?> clazz) {
        if (clazz == Integer.class || clazz == int.class)   return INT32;
        if (clazz == Long.class    || clazz == long.class)  return INT64;
        if (clazz == Float.class   || clazz == float.class) return FLOAT32;
        if (clazz == Double.class  || clazz == double.class) return FLOAT64;
        if (clazz == Boolean.class || clazz == boolean.class) return BOOLEAN;
        if (clazz == String.class) return STRING;
        return OBJECT;
    }
}
