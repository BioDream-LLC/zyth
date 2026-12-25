import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;

public class sort {
    record Pair(long a, long b) {}

    public static void main(String[] args) {
        long[] xs = new long[300000];
        long s = 12345;
        for (int i = 0; i < 300000; i++) {
            s = (s * 75 + 12345) % 65537;
            xs[i] = s % 1000000;
        }
        long[] ys = xs.clone();
        Arrays.sort(ys);
        ArrayList<Pair> pairs = new ArrayList<>();
        for (int i = 0; i < 50000; i++) pairs.add(new Pair(xs[i] % 100, xs[i]));
        pairs.sort(Comparator.comparingLong(Pair::a)); // stable
        System.out.println(ys[0] + " " + ys[ys.length - 1] + " " + ys[150000] + " " + pairs.get(0).a() + " " + pairs.get(pairs.size() - 1).a());
    }
}
