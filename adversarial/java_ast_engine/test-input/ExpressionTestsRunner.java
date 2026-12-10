public class ExpressionTestsRunner {

    public static void main(String[] args) {

        System.out.println(ExpressionTests.test1(3, 5));
        System.out.println(ExpressionTests.test2(3L, 5L));
        System.out.println(ExpressionTests.test3(1.5, 2.5));
        System.out.println(ExpressionTests.test4("foo", "bar"));
        System.out.println(ExpressionTests.test5());
        System.out.println(ExpressionTests.test6(3, 5));

        System.out.println(
            ExpressionTests.test7(new int[]{2, 4, 6}, 0, 1)
        );

        System.out.println(ExpressionTests.test8(3, 5));
        System.out.println(ExpressionTests.test9(7));
        System.out.println(ExpressionTests.test10(3, 5));
        System.out.println(ExpressionTests.test11(2, 3, 4));
        System.out.println(ExpressionTests.test12(2, 3));
        System.out.println(ExpressionTests.test13());
        System.out.println(ExpressionTests.test14(9));
    }
}
