
package org.adversarial.engine;

import com.github.javaparser.*;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.body.VariableDeclarator;
import com.github.javaparser.ast.expr.NameExpr;

import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.CombinedTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.ReflectionTypeSolver;

import java.nio.file.Path;
import java.nio.file.Paths;

public class Main {

    public static void main(String[] args) throws Exception {

        if (args.length == 0) {
            System.out.println("Usage: java-ast-engine <Java-file>");
            return;
        }

        Path sourceFile = Paths.get(args[0]);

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
                parser.parse(sourceFile);

        if (!result.isSuccessful() || result.getResult().isEmpty()) {
            System.out.println("PARSING FAILED");

            result.getProblems().forEach(System.out::println);
            System.exit(1);
        }

        CompilationUnit cu = result.getResult().get();

        System.out.println("PARSING SUCCESSFUL");
        System.out.println("\n--- VARIABLE DECLARATIONS ---");

        for (VariableDeclarator variable :
                cu.findAll(VariableDeclarator.class)) {

            System.out.println(
                    variable.getType() + " " + variable.getName()
            );
        }

        System.out.println("\n--- SYMBOL RESOLUTION ---");

        for (NameExpr expression : cu.findAll(NameExpr.class)) {

            try {
                var declaration = expression.resolve();

                System.out.println(
                        expression + " -> " +
                        declaration.getName() +
                        " [Resolved]"
                );

            } catch (Exception e) {

                System.out.println(
                        expression + " -> [Unresolved]"
                );
            }
        }

        System.out.println("\n--- TRANSFORMED SOURCE ---");
        System.out.println(cu.toString());
    }
}
