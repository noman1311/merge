public class ExpressionTests {
    private static int fieldA = 1;
    private static int fieldB = 2;

    public static int test1(int a, int b) { return a + b; }
    public static long test2(long a, long b) { return a + b; }
    public static double test3(double a, double b) { return a + b; }
    public static String test4(String a, String b) { return a + b; }
    public static int test5() { return getA() + getB(); }
    public static int test6(int a, int b) { return a * b; }
    public static int test7(int[] values, int i, int j) { return values[i] + values[j]; }
    public static int test8(int a, int b) { return a++ + b; }
    public static int test9(int a) { return a + 10; }
    public static int test10(int a, int b) { int local = a; return local + b; }
    public static int test11(int a, int b, int c) { return a + b * c; }
    public static int test12(int a, int b) { return (a + b) + 1; }
    public static int test13() { return fieldA + fieldB; }
    public static int test14(int value) { { int shadow = value; return shadow + 1; } }
    private static int getA() { return 10; }
    private static int getB() { return 20; }
}
