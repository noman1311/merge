import com.sun.source.tree.*;
import com.sun.source.util.*;
import javax.tools.*;
import javax.lang.model.element.*;
import java.io.*;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.*;

/** Independent check: is `edited` the same program as `original` up to local-variable names,
 *  declared-unused locals and swaps of simple commutative operands? Uses javac's own scoping.
 *  stdin:  id TAB base64(original) TAB base64(edited) TAB deadName,deadName
 *  stdout: id TAB SAME | DIFFERENT | UNPARSED */
public class AlphaCheck {
    static final JavaCompiler JC = ToolProvider.getSystemJavaCompiler();
    static final StandardJavaFileManager FM = JC.getStandardFileManager(d -> {}, null, null);

    static List<String> signature(String code, Set<String> dead) throws IOException {
        var src = new SimpleJavaFileObject(URI.create("string:///W.java"), JavaFileObject.Kind.SOURCE) {
            public CharSequence getCharContent(boolean i) { return "class W {\n" + code + "\n}"; }
        };
        boolean[] syntaxError = {false};
        JavacTask task = (JavacTask) JC.getTask(null, FM, d -> {
            if (d.getCode().startsWith("compiler.err.expected") || d.getCode().startsWith("compiler.err.illegal"))
                syntaxError[0] = true;
        }, List.of("-proc:none", "-XDshould-stop.at=FLOW", "-Xmaxerrs", "10000"), null, List.of(src));
        var units = task.parse();
        task.analyze();
        if (syntaxError[0]) return null;
        Trees trees = Trees.instance(task);
        List<String> out = new ArrayList<>();
        Map<Element, Integer> locals = new HashMap<>();
        var scanner = new TreePathScanner<Void, Void>() {
            public Void scan(Tree t, Void v) {
                if (t == null) { out.add("-"); return null; }
                if (t instanceof VariableTree x && dead.contains(x.getName().toString())) return null;
                out.add("(" + t.getKind());
                super.scan(t, v);
                out.add(")");
                return null;
            }
            public Void visitVariable(VariableTree n, Void v) {
                Element e = trees.getElement(getCurrentPath());
                if (e != null && (e.getKind() == ElementKind.LOCAL_VARIABLE || e.getKind() == ElementKind.PARAMETER
                        || e.getKind() == ElementKind.EXCEPTION_PARAMETER || e.getKind() == ElementKind.RESOURCE_VARIABLE)) {
                    locals.put(e, locals.size());
                    out.add("DECL" + locals.get(e));
                } else out.add("FIELD " + n.getName());
                return super.visitVariable(n, v);
            }
            public Void visitIdentifier(IdentifierTree n, Void v) {
                Element e = trees.getElement(getCurrentPath());
                out.add(locals.containsKey(e) ? "LOCAL" + locals.get(e) : "NAME " + n.getName());
                return null;
            }
            public Void visitMemberSelect(MemberSelectTree n, Void v) { out.add("." + n.getIdentifier()); return super.visitMemberSelect(n, v); }
            public Void visitMemberReference(MemberReferenceTree n, Void v) { out.add("::" + n.getName()); return super.visitMemberReference(n, v); }
            public Void visitMethod(MethodTree n, Void v) { out.add("METHOD " + n.getName()); return super.visitMethod(n, v); }
            public Void visitClass(ClassTree n, Void v) { out.add("CLASS " + n.getSimpleName()); return super.visitClass(n, v); }
            public Void visitLiteral(LiteralTree n, Void v) { out.add("LIT " + n.getValue()); return null; }
            public Void visitPrimitiveType(PrimitiveTypeTree n, Void v) { out.add("" + n.getPrimitiveTypeKind()); return null; }
            public Void visitModifiers(ModifiersTree n, Void v) { out.add("MOD " + n.getFlags()); return super.visitModifiers(n, v); }
            public Void visitLabeledStatement(LabeledStatementTree n, Void v) { out.add("LABEL " + n.getLabel()); return super.visitLabeledStatement(n, v); }
            public Void visitBreak(BreakTree n, Void v) { out.add("BREAK " + n.getLabel()); return null; }
            public Void visitContinue(ContinueTree n, Void v) { out.add("CONTINUE " + n.getLabel()); return null; }
            public Void visitBinary(BinaryTree n, Void v) {
                boolean simple = isSimple(n.getLeftOperand()) && isSimple(n.getRightOperand());
                boolean commutative = switch (n.getKind()) {
                    case MULTIPLY, AND, OR, XOR, EQUAL_TO, NOT_EQUAL_TO -> true;
                    default -> false;
                };
                if (!(simple && commutative)) return super.visitBinary(n, v);
                int start = out.size();
                scan(n.getLeftOperand(), v);
                List<String> left = new ArrayList<>(out.subList(start, out.size()));
                out.subList(start, out.size()).clear();
                scan(n.getRightOperand(), v);
                List<String> right = new ArrayList<>(out.subList(start, out.size()));
                out.subList(start, out.size()).clear();
                boolean flip = left.toString().compareTo(right.toString()) > 0;
                out.addAll(flip ? right : left);
                out.addAll(flip ? left : right);
                return null;
            }
            boolean isSimple(ExpressionTree e) { return e instanceof IdentifierTree || e instanceof LiteralTree; }
        };
        for (var u : units) scanner.scan(new TreePath(u), null);
        return out;
    }

    public static void main(String[] args) throws IOException {
        var in = new BufferedReader(new InputStreamReader(System.in));
        var cache = new HashMap<String, List<String>>();
        for (String line; (line = in.readLine()) != null; ) {
            String[] f = line.split("\t", -1);
            String a = new String(Base64.getDecoder().decode(f[1]), StandardCharsets.UTF_8);
            String b = new String(Base64.getDecoder().decode(f[2]), StandardCharsets.UTF_8);
            String verdict;
            try {
                Set<String> dead = f[3].isEmpty() ? Set.of() : Set.of(f[3].split(","));
                if (cache.size() > 50) cache.clear();
                var x = cache.containsKey(a) ? cache.get(a) : signature(a, Set.of());
                cache.put(a, x);
                var y = signature(b, dead);
                verdict = x == null || y == null ? "UNPARSED" : x.equals(y) ? "SAME" : "DIFFERENT";
            } catch (Throwable t) { verdict = "UNPARSED"; }
            System.out.println(f[0] + "\t" + verdict);
        }
    }
}
