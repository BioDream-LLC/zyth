import java.util.Arrays;

public class sieve {
    public static void main(String[] a) {
        int n = 2000000;
        boolean[] is = new boolean[n + 1];
        Arrays.fill(is, true);
        is[0] = false;
        is[1] = false;
        for (int i = 2; (long) i * i <= n; i++) {
            if (is[i]) {
                for (int j = i * i; j <= n; j += i) is[j] = false;
            }
        }
        int count = 0;
        for (boolean b : is) if (b) count++;
        System.out.println(count);
    }
}
