import java.io.OutputStream;
import java.io.PrintStream;

/** Java after warm-up: each program's main run 40 times in one JVM (output thrown away), then
 *  the best of the next 15 runs in ms. Shows what the JIT reaches in a long-running process.
 *  Usage: java Warm fib words sieve text structs sort */
public class Warm {
    public static void main(String[] names) throws Exception {
        PrintStream out = System.out;
        PrintStream nul = new PrintStream(OutputStream.nullOutputStream());
        for (String n : names) {
            var m = Class.forName(n).getMethod("main", String[].class);
            System.setOut(nul);
            for (int i = 0; i < 40; i++) m.invoke(null, (Object) new String[0]);
            double best = Double.MAX_VALUE;
            for (int i = 0; i < 15; i++) {
                long t = System.nanoTime();
                m.invoke(null, (Object) new String[0]);
                best = Math.min(best, (System.nanoTime() - t) / 1e6);
            }
            System.setOut(out);
            System.out.printf("%s %.2f%n", n, best);
        }
    }
}
