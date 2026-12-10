
package org.adversarial.engine;

import com.github.javaparser.*;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.body.VariableDeclarator;
import com.github.javaparser.ast.expr.*;

import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.CombinedTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.ReflectionTypeSolver;
import com.github.javaparser.resolution.declarations.ResolvedValueDeclaration;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;

public class ExpressionTransformer {

    private static boolean isSafeOperand(Expression expression) {

        // Integer literals have no side effects.
        if (expression instanceof IntegerLiteralExpr) {
            return true;
        }

        // Only resolved local variables and parameters are allowed.
        if (expression instanceof NameExpr) {
            try {
                ResolvedValueDeclaration declaration =
                        ((NameExpr) expression).resolve();

                return declaration.isParameter()
                        || declaration.isVariable();

            } catch (Exception e) {
                return false;
            }
        }

        return false;
    }

    private static boolean isSafeIntegerAddition(
            BinaryExpr expression) {

        if (expression.getOperator() != BinaryExpr.Operator.PLUS) {
            return false;
        }

        if (!isSafeOperand(expression.getLeft())
                || !isSafeOperand(expression.getRight())) {
            return false;
        }

        try {
            String type = expression.calculateResolvedType().describe();

            return Set.of("int", "long").contains(type);

        } catch (Exception e) {
            return false;
        }
    }

    public static void main(String[] args) throws Exception {

        if (args.length < 1) {
            System.out.println(
                    "Usage: ExpressionTransformer <input.java> [output.java]"
            );
            return;
        }

        Path input = Path.of(args[0]);

        CombinedTypeSolver typeSolver =
                new CombinedTypeSolver();

        typeSolver.add(new ReflectionTypeSolver());

        ParserConfiguration configuration =
                new ParserConfiguration();

        configuration.setLanguageLevel(
                ParserConfiguration.LanguageLevel.JAVA_17
        );

        configuration.setSymbolResolver(
                new JavaSymbolSolver(typeSolver)
        );

        JavaParser parser = new JavaParser(configuration);

        ParseResult<CompilationUnit> result =
                parser.parse(input);

        if (!result.isSuccessful() || result.getResult().isEmpty()) {
            System.err.println("PARSING FAILED");
            result.getProblems().forEach(System.err::println);
            System.exit(1);
        }

        CompilationUnit cu = result.getResult().get();

        System.out.println("PARSING SUCCESSFUL");

        int changed = 0;

        // One transformation per input file for the initial pilot.
        for (BinaryExpr expression :
                cu.findAll(BinaryExpr.class)) {

            if (!isSafeIntegerAddition(expression)) {
                continue;
            }

            Expression originalLeft = expression.getLeft().clone();
            Expression originalRight = expression.getRight().clone();

            expression.setLeft(originalRight);
            expression.setRight(originalLeft);

            changed = 1;

            System.out.println(
                    "TRANSFORMATION: " +
                    originalLeft + " + " + originalRight +
                    " -> " +
                    originalRight + " + " + originalLeft
            );

            break;
        }

        System.out.println("TRANSFORMATIONS APPLIED: " + changed);

        String transformedSource = cu.toString();

        if (args.length >= 2) {
            Path output = Path.of(args[1]);

            if (output.toAbsolutePath().normalize()
                    .equals(input.toAbsolutePath().normalize())) {
                throw new IllegalArgumentException(
                        "Input and output paths must be different."
                );
            }

            Files.writeString(output, transformedSource);

            System.out.println("OUTPUT SAVED: " + output);
        }

        System.out.println("\n--- TRANSFORMED SOURCE ---");
        System.out.println(transformedSource);
    }
}
