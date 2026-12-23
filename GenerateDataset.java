import java.awt.Color;
import java.awt.Font;
import java.awt.font.FontRenderContext;
import java.awt.font.TextLayout;
import java.nio.file.*;
import java.util.*;
import java.util.stream.*;
import org.apache.myfaces.custom.captcha.util.*;
import org.springframework.mock.web.MockHttpServletResponse;

/** Every text fits whole in the image. Usage: GenerateDataset <count> <out dir> <doubles ratio> <extreme widths ratio> <seed> [dirs whose texts must not be reused...] */
public class GenerateDataset {
    static final String CHARS = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZbcdefghijklmnopqrstuvwxyz";

    /** The distortion moves each row up to 5 px to the right. */
    static final int MAX_SHIFT = 5;

    /** The library draws from x=50 on a 290 px image without checking the width, so long texts lose their last letter. */
    static boolean fits(String text) {
        FontRenderContext frc = new FontRenderContext(null, true, false);
        for (int style : new int[] {Font.PLAIN, Font.BOLD}) { // it picks one of the two at random
            double right = 50 + new TextLayout(text, new Font("Arial", style, 60), frc).getBounds().getMaxX();
            if (right + MAX_SHIFT > 288) return false; // the last column is the border
        }
        return true;
    }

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
        int length = 5 + r.nextInt(2);
        while (texts.size() < n) {
            char[] c = new char[length]; // kept until a text is accepted, so both lengths stay equally common
            for (int i = 0; i < c.length; i++) c[i] = CHARS.charAt(r.nextInt(CHARS.length()));
            // Oversample very wide and very narrow texts: they shift where each position falls.
            if (r.nextDouble() < extremes) {
                String group = r.nextBoolean() ? "WMmwGOQ" : "lIijtfr";
                for (int i = 0; i < c.length; i++) if (r.nextDouble() < 0.6) c[i] = group.charAt(r.nextInt(group.length()));
            }
            // Oversample repeated neighbours: they are the hard case.
            if (r.nextDouble() < doubles) {
                int i = r.nextInt(c.length - 1);
                c[i + 1] = c[i];
                if (i < c.length - 2 && r.nextInt(4) == 0) c[i + 2] = c[i];
            }
            String t = new String(c);
            if (!fits(t)) continue;
            if (used.add(t.toLowerCase(Locale.ROOT))) {
                texts.add(t);
                length = 5 + r.nextInt(2);
            }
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
