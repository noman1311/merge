public class ExpressionTests {

    // Should be eligible
    public static int test1(int a, int b) {
        return a + b;
    }

    // Should be eligible if supported by the transformer
    public static long test2(long a, long b) {
        return a + b;
    }

    // Should remain unchanged: floating-point arithmetic
    public static double test3(double a, double b) {
        return a + b;
    }

    // Should remain unchanged: string concatenation
    public static String test4(String a, String b) {
        return a + b;
    }

    // Should remain unchanged: method calls
    public static int test5() {
        return getA() + getB();
    }

    // Should remain unchanged: multiplication
    public static int test6(int a, int b) {
        return a * b;
    }

    private static int getA() {
        return 10;
    }

    private static int getB() {
        return 20;
    }
}
