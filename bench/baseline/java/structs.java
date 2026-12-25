public class structs {
    record P(double x, double y, double vx, double vy) {}

    static P[] step(P[] ps, double dt) {
        P[] out = new P[ps.length];
        for (int i = 0; i < ps.length; i++) {
            P p = ps[i];
            out[i] = new P(p.x() + p.vx() * dt, p.y() + p.vy() * dt, p.vx() * 0.99, p.vy() - 9.8 * dt);
        }
        return out;
    }

    public static void main(String[] a) {
        P[] ps = new P[1000];
        for (int i = 0; i < 1000; i++) ps[i] = new P(i, 0, 1, i % 7);
        for (int k = 0; k < 200; k++) ps = step(ps, 0.01);
        double sx = 0;
        for (P p : ps) sx += p.x() + p.y();
        System.out.printf("%.3f%n", sx);
    }
}
