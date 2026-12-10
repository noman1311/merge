public class Sample {

    public static int calculate(int a, int b) {
        return a + b;
    }

    public static int calculateWithLiteral(int a) {
        return a + 10;
    }

    public static String concatenate(String a, String b) {
        return a + b;
    }

    public static int calculateWithCalls() {
        return getFirst() + getSecond();
    }

    private static int getFirst() {
        return 10;
    }

    private static int getSecond() {
        return 20;
    }

    public static void main(String[] args) {
        System.out.println(calculate(4, 7));
    }
}