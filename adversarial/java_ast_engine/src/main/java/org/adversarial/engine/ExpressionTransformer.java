package org.adversarial.engine;

import com.github.javaparser.JavaParser;
import com.github.javaparser.ParseResult;
import com.github.javaparser.ParserConfiguration;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.expr.BinaryExpr;
import com.github.javaparser.ast.expr.Expression;
import com.github.javaparser.ast.expr.IntegerLiteralExpr;
import com.github.javaparser.ast.expr.LongLiteralExpr;
import com.github.javaparser.ast.expr.NameExpr;
import com.github.javaparser.resolution.declarations.ResolvedValueDeclaration;
import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.CombinedTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.ReflectionTypeSolver;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.annotations.SerializedName;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class ExpressionTransformer {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    private static final class Transformation {
        final int line;
        final int column;
        final String before;
        final String after;
        @SerializedName("resolved_type")
        final String type;

        Transformation(int line, int column, String before, String after, String type) {
            this.line = line;
            this.column = column;
            this.before = before;
            this.after = after;
            this.type = type;
        }
    }

    private static boolean isSafeOperand(Expression expression) {
        if (expression instanceof IntegerLiteralExpr || expression instanceof LongLiteralExpr) {
            return true;
        }
        if (!(expression instanceof NameExpr)) {
            return false;
        }
        try {
            ResolvedValueDeclaration declaration = ((NameExpr) expression).resolve();
            return !declaration.isField() &&
                    (declaration.isParameter() || declaration.isVariable());
        } catch (RuntimeException exception) {
            System.err.println("REJECTED unresolved operand '" + expression + "': " + exception.getMessage());
            return false;
        }
    }

    private static String resolvedType(BinaryExpr expression) {
        try {
            String type = expression.calculateResolvedType().describe();
            return type.equals("int") || type.equals("long") ? type : null;
        } catch (RuntimeException exception) {
            System.err.println("REJECTED unresolved expression '" + expression + "': " + exception.getMessage());
            return null;
        }
    }

    private static boolean isEligible(BinaryExpr expression) {
        if (expression.getOperator() != BinaryExpr.Operator.PLUS) return false;
        if (!isSafeOperand(expression.getLeft()) || !isSafeOperand(expression.getRight())) return false;
        return resolvedType(expression) != null;
    }

    private static Map<String, Object> report(Path input, Path output, int eligible,
                                               int skipped, List<Transformation> transformations) {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("attack_type", "expression_commutativity");
        result.put("input", input.toString());
        result.put("output", output.toString());
        result.put("eligible_count", eligible);
        result.put("transformation_count", transformations.size());
        result.put("skipped_count", skipped);
        result.put("transformations", transformations);
        result.put("validation_status", "not_run");
        return result;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            throw new IllegalArgumentException("Usage: ExpressionTransformer <input.java> <output.java> [report.json]");
        }
        Path input = Path.of(args[0]);
        Path output = Path.of(args[1]);
        Path report = args.length == 3 ? Path.of(args[2]) : Path.of(args[1] + ".report.json");
        if (output.toAbsolutePath().normalize().equals(input.toAbsolutePath().normalize())) {
            throw new IllegalArgumentException("Input and output paths must be different.");
        }

        CombinedTypeSolver solver = new CombinedTypeSolver();
        solver.add(new ReflectionTypeSolver());
        ParserConfiguration configuration = new ParserConfiguration()
                .setLanguageLevel(ParserConfiguration.LanguageLevel.JAVA_17)
                .setSymbolResolver(new JavaSymbolSolver(solver));
        ParseResult<CompilationUnit> parse = new JavaParser(configuration).parse(input);
        if (!parse.isSuccessful() || parse.getResult().isEmpty()) {
            parse.getProblems().forEach(problem -> System.err.println("PARSING ERROR: " + problem));
            throw new IllegalArgumentException("Could not parse input: " + input);
        }

        CompilationUnit unit = parse.getResult().get();
        List<BinaryExpr> expressions = new ArrayList<>(unit.findAll(BinaryExpr.class));
        List<Transformation> transformations = new ArrayList<>();
        int eligible = 0;
        int skipped = 0;
        for (BinaryExpr expression : expressions) {
            if (expression.getOperator() != BinaryExpr.Operator.PLUS) continue;
            if (!isEligible(expression)) {
                skipped++;
                System.out.println("SKIPPED at " + expression.getBegin().map(p -> p.toString()).orElse("unknown") +
                        ": " + expression + " (unsafe operands or unresolved/non-int-or-long type)");
                continue;
            }
            eligible++;
            String type = resolvedType(expression);
            Expression left = expression.getLeft().clone();
            Expression right = expression.getRight().clone();
            int line = expression.getBegin().map(p -> p.line).orElse(-1);
            int column = expression.getBegin().map(p -> p.column).orElse(-1);
            String before = left + " + " + right;
            String after = right + " + " + left;
            expression.setLeft(right);
            expression.setRight(left);
            transformations.add(new Transformation(line, column, before, after, type));
            System.out.println("TRANSFORMATION: " + before + " -> " + after + " [" + type + "]");
        }

        Path outputParent = output.toAbsolutePath().getParent();
        Path reportParent = report.toAbsolutePath().getParent();
        if (outputParent != null) Files.createDirectories(outputParent);
        if (reportParent != null) Files.createDirectories(reportParent);
        Files.writeString(output, unit.toString());
        Files.writeString(report, GSON.toJson(report(input, output, eligible, skipped, transformations)));
        System.out.println("ELIGIBLE: " + eligible + ", TRANSFORMED: " + transformations.size() + ", SKIPPED: " + skipped);
        System.out.println("OUTPUT SAVED: " + output);
        System.out.println("JSON REPORT SAVED: " + report);
    }
}
