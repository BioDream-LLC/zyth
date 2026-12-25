import java.util.HashMap;

public class words {
    public static void main(String[] a) {
        HashMap<String, Long> counts = new HashMap<>();
        for (int i = 0; i < 300000; i++) {
            String w = "w" + (i % 1000);
            counts.merge(w, 1L, Long::sum);
        }
        System.out.println(counts.size() + " " + counts.get("w7"));
    }
}
