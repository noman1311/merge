public class Sample {

    public static int calculate(int number) {

        int result = number + 10;

        if (result > 15) {
            result = result * 2;
        }

        return result;
    }

    public static void main(String[] args) {

        int output = calculate(5);

        System.out.println(output);
    }
}