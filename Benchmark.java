import java.io.PrintWriter;
import java.util.*;
import java.util.concurrent.*;

/**
 * Parallel Merge Sort (PMS) vs Parallel Quick Sort (PQS) - experimental evaluation.
 * Algorithms 1-4 of the report: spawn = fork(), sync = join().
 *
 * Run:  javac Benchmark.java
 *       java -Xss1g -Xmx3g Benchmark
 * Output: results.csv  (plus a short environment summary on the screen)
 */
public class Benchmark {

    static final int CUTOFF = 8192;   // below this size: same recursion, but no new tasks
    static final int WARMUP = 3;      // unmeasured runs (JIT warm-up)
    static final int RUNS = 10;       // measured runs, median is reported

    // ---------- Algorithm 1 + 2: Parallel Merge Sort ----------
    static class PMS extends RecursiveAction {
        int[] A, B; int l, r;
        PMS(int[] A, int[] B, int l, int r) { this.A = A; this.B = B; this.l = l; this.r = r; }

        protected void compute() {
            if (r - l <= 1) return;
            int m = l + (r - l) / 2;
            if (r - l <= CUTOFF) {
                new PMS(A, B, l, m).compute();
                new PMS(A, B, m, r).compute();
            } else {
                PMS left = new PMS(A, B, l, m);
                left.fork();                      // spawn
                new PMS(A, B, m, r).compute();
                left.join();                      // sync
            }
            merge(A, B, l, m, r);
        }
    }

    static void merge(int[] A, int[] B, int l, int m, int r) {
        int i = l, j = m, k = l;
        while (i < m && j < r) B[k++] = (A[i] <= A[j]) ? A[i++] : A[j++];
        while (i < m) B[k++] = A[i++];
        while (j < r) B[k++] = A[j++];
        for (k = l; k < r; k++) A[k] = B[k];
    }

    // ---------- Algorithm 3 + 4: Parallel Quick Sort ----------
    static class PQS extends RecursiveAction {
        int[] A; int l, r;
        PQS(int[] A, int l, int r) { this.A = A; this.l = l; this.r = r; }

        protected void compute() {
            if (r - l <= 1) return;
            int p = partition(A, l, r);
            if (r - l <= CUTOFF) {
                new PQS(A, l, p).compute();
                new PQS(A, p + 1, r).compute();
            } else {
                PQS left = new PQS(A, l, p);
                left.fork();                      // spawn
                new PQS(A, p + 1, r).compute();
                left.join();                      // sync
            }
        }
    }

    static int partition(int[] A, int l, int r) {   // Lomuto, pivot = last element
        int pivot = A[r - 1], i = l;
        for (int j = l; j <= r - 2; j++)
            if (A[j] <= pivot) { int t = A[i]; A[i] = A[j]; A[j] = t; i++; }
        int t = A[i]; A[i] = A[r - 1]; A[r - 1] = t;
        return i;
    }

    // ---------- Inputs ----------
    static int[] makeInput(String type, int n) {
        int[] a = new int[n];
        Random rnd = new Random(42);                  // fixed seed: same input every run
        for (int i = 0; i < n; i++) {
            if (type.equals("random"))      a[i] = rnd.nextInt();
            else if (type.equals("sorted")) a[i] = i;
            else                            a[i] = 7;   // "equal": all keys identical
        }
        return a;
    }

    // ---------- Timing ----------
    static double runOnce(String alg, int[] input, ForkJoinPool pool) {
        int[] a = input.clone();                       // fresh copy for every run
        int[] b = new int[a.length];                   // allocated outside the timed region
        System.gc();
        long t0 = System.nanoTime();
        if (alg.equals("PMS")) pool.invoke(new PMS(a, b, 0, a.length));
        else                   pool.invoke(new PQS(a, 0, a.length));
        long t1 = System.nanoTime();
        for (int i = 1; i < a.length; i++)             // correctness check
            if (a[i - 1] > a[i]) throw new AssertionError(alg + " failed to sort");
        return (t1 - t0) / 1e6;
    }

    static double median(String alg, int[] input, ForkJoinPool pool) {
        for (int i = 0; i < WARMUP; i++) runOnce(alg, input, pool);
        double[] t = new double[RUNS];
        for (int i = 0; i < RUNS; i++) t[i] = runOnce(alg, input, pool);
        Arrays.sort(t);
        return (t[RUNS / 2 - 1] + t[RUNS / 2]) / 2;
    }

    static PrintWriter out;

    static void measure(String exp, String input, int n, int p, ForkJoinPool pool) {
        int[] a = makeInput(input, n);
        for (String alg : new String[]{"PMS", "PQS"}) {
            double ms = median(alg, a, pool);
            out.printf(Locale.US, "%s,%s,%s,%d,%d,%.3f%n", exp, alg, input, n, p, ms);
            out.flush();
            System.out.printf(Locale.US, "  %s %s %-6s n=%-9d p=%-2d %10.2f ms%n", exp, alg, input, n, p, ms);
        }
    }

    public static void main(String[] args) throws Exception {
        int cores = Runtime.getRuntime().availableProcessors();
        String cpu = System.getenv("PROCESSOR_IDENTIFIER");
        System.out.println("CPU: " + (cpu != null ? cpu : "see Task Manager"));
        System.out.println("Logical processors: " + cores);
        System.out.println("Java: " + System.getProperty("java.version"));

        out = new PrintWriter("results.csv");
        out.println("experiment,algorithm,input,n,threads,median_ms");

        // E2: different input sizes, random keys, 1 thread and all threads
        System.out.println("E2: input size");
        for (int p : new int[]{1, cores}) {
            ForkJoinPool pool = new ForkJoinPool(p);
            for (int k = 16; k <= 24; k += 2) measure("E2", "random", 1 << k, p, pool);
            pool.shutdown();
        }

        // E3: speedup, n = 2^24, p = 1, 2, 4, ... cores
        System.out.println("E3: number of threads");
        for (int p = 1; ; p = Math.min(2 * p, cores)) {
            ForkJoinPool pool = new ForkJoinPool(p);
            measure("E3", "random", 1 << 24, p, pool);
            pool.shutdown();
            if (p == cores) break;
        }

        // E5: input characteristics (small n, because Quick Sort's worst case is quadratic)
        System.out.println("E5: input type");
        ForkJoinPool pool = new ForkJoinPool(cores);
        for (String input : new String[]{"random", "sorted", "equal"})
            for (int k = 14; k <= 16; k++) measure("E5", input, 1 << k, cores, pool);
        pool.shutdown();

        out.close();
        System.out.println("Done: results.csv");
    }
}