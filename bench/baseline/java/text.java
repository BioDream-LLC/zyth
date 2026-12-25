import java.util.ArrayList;

public class text {
    public static void main(String[] a) {
        ArrayList<String> lines = new ArrayList<>();
        for (int i = 0; i < 100000; i++) lines.add(i + "," + (i * 3) + ",name" + (i % 97));
        long total = 0;
        String longest = "";
        for (String line : lines) {
            String[] parts = line.split(",");
            try {
                total += Long.parseLong(parts[1]);
            } catch (NumberFormatException e) {
            }
            if (parts[2].length() > longest.length()) longest = parts[2];
        }
        System.out.println(total + " " + longest + " " + String.join("\n", lines).length());
    }
}
