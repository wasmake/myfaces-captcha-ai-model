import java.awt.Color;
import java.nio.file.*;
import java.util.*;
import java.util.stream.*;
import org.apache.myfaces.custom.captcha.util.*;
import org.springframework.mock.web.MockHttpServletResponse;

/** Usage: GenerateDataset <count> <out dir> <doubles ratio> <extreme widths ratio> <seed> [dirs whose texts must not be reused...] */
public class GenerateDataset {
    static final String CHARS = "23456789ABCDEFGHJKLMNPRTUVWXYdefhmnrt";

    static String key(Path p) { return p.getFileName().toString().replace(".png", "").toLowerCase(Locale.ROOT); }

    public static void main(String[] a) throws Exception {
        int n = Integer.parseInt(a[0]);
        Path out = Files.createDirectories(Paths.get(a[1]));
        double doubles = Double.parseDouble(a[2]);
        double extremes = Double.parseDouble(a[3]);
        Random r = new Random(Long.parseLong(a[4]));
        Set<String> used = new HashSet<>();
        for (int i = 5; i < a.length; i++)
            try (Stream<Path> s = Files.list(Paths.get(a[i]))) { s.forEach(p -> used.add(key(p))); }
        List<String> texts = new ArrayList<>();
        while (texts.size() < n) {
            char[] c = new char[5];
            for (int i = 0; i < 5; i++) c[i] = CHARS.charAt(r.nextInt(CHARS.length()));
            // Oversample very wide and very narrow texts: they shift where each position falls.
            if (r.nextDouble() < extremes) {
                String group = r.nextBoolean() ? "WMm" : "tfr";
                for (int i = 0; i < 5; i++) if (r.nextDouble() < 0.6) c[i] = group.charAt(r.nextInt(3));
            }
            // Oversample repeated neighbours: they are the hard case.
            if (r.nextDouble() < doubles) {
                int i = r.nextInt(4);
                c[i + 1] = c[i];
                if (i < 3 && r.nextInt(4) == 0) c[i + 2] = c[i];
            }
            String t = new String(c);
            if (used.add(t.toLowerCase(Locale.ROOT))) texts.add(t);
        }
        texts.parallelStream().forEach(t -> {
            try {
                Color end = ColorGenerator.generateRandomColor(null);
                Color start = ColorGenerator.generateRandomColor(end);
                MockHttpServletResponse res = new MockHttpServletResponse();
                new CAPTCHAImageGenerator().generateImage(res, t, start, end);
                Files.write(out.resolve(t + ".png"), res.getContentAsByteArray());
            } catch (java.io.IOException e) { throw new java.io.UncheckedIOException(e); }
        });
    }
}
