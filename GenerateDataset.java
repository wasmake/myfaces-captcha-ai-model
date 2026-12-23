import java.awt.*;
import java.awt.font.*;
import java.awt.geom.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.lang.reflect.Method;
import java.nio.file.*;
import java.util.*;
import java.util.List;
import java.util.stream.*;
import javax.imageio.ImageIO;
import org.apache.myfaces.custom.captcha.util.*;

/**
 * Same drawing as the library, with any font and control over the letters that the right border cuts.
 * Usage: GenerateDataset <count> <out dir> <cut ratio> <doubles ratio> <extreme widths ratio> <seed> <fonts.tsv> [dirs whose texts must not be reused...]
 * Each line of fonts.tsv is "weight<TAB>size variation<TAB>path to a font file".
 * In the file names, "_" stands for the first cut letter: "CMd8_.png" has a cut fifth letter.
 */
public class GenerateDataset {
    static final String CHARS = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZbcdefghijklmnopqrstuvwxyz";
    static final int W = 290, H = 81;
    /** Pixels that the distortion moves each row to the right. */
    static final int[] ROW_SHIFT = {0, 1, 1, 0, 0, 0, 0, -1, -1, -2, -2, -3, -3, -4, -4, -5, -5, -5, -6, -6, -7, -7, -7, -8, -8, -8, -8, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -8, -8, -8, -8, -7, -7, -7, -6, -6, -6, -5, -5, -4, -4, -3, -3, -2, -2, -1, -1, -1, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6};
    /** A letter that loses less than LEGIBLE of its ink is read as usual; from CUT on it is marked. In between, the text is skipped. */
    static final double LEGIBLE = 0.04, CUT = 0.10;
    static final FontRenderContext FRC = new FontRenderContext(null, true, false);
    static final Method GRADIENT = method("applyCurrentGradientPaint"), NOISE = method("applyNoiseOnImage"), BORDERS = method("drawBorders");

    record Job(String text, Font font, String name) {}

    static Method method(String name) {
        for (Method m : CAPTCHAImageGenerator.class.getDeclaredMethods())
            if (m.getName().equals(name)) { m.setAccessible(true); return m; }
        throw new IllegalStateException(name);
    }

    /** Share of the ink of letter i that falls beyond the right border. */
    static double lost(String text, int i, Font font) {
        double x = 50 + (i == 0 ? 0 : new TextLayout(text.substring(0, i), font, FRC).getAdvance());
        BufferedImage b = new BufferedImage(120, H, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = b.createGraphics();
        new TextLayout(text.substring(i, i + 1), font, FRC).draw(g, 20, 60);
        g.dispose();
        int all = 0, out = 0;
        for (int row = 0; row < H; row++)
            for (int c = 0; c < 120; c++)
                if (b.getRaster().getSample(c, row, 0) > 127) {
                    all++;
                    if (x + c - 20 + ROW_SHIFT[row] >= W - 1) out++; // the last column is the border
                }
        return all == 0 ? 0 : out / (double) all;
    }

    /** What can be read: the whole text, the text up to the first cut letter plus "_", or null if it is a borderline case. */
    static String readable(String text, Font font) {
        if (50 + new TextLayout(text, font, FRC).getBounds().getMaxX() < W - 10) return text;
        for (int i = text.length() - 3; i < text.length(); i++) {
            double lost = lost(text, i, font);
            if (lost >= CUT) return text.substring(0, i) + "_";
            if (lost > LEGIBLE) return null;
        }
        return text;
    }

    /** Some fonts draw I with serifs, which looks like the 1 of others. */
    static boolean serifI(Font font) {
        Rectangle2D b = new TextLayout("I", font, FRC).getBounds();
        return b.getWidth() > 0.33 * b.getHeight();
    }

    static String key(Path p) { return p.getFileName().toString().replace(".png", "").toLowerCase(Locale.ROOT); }

    static void draw(Job j, Path out) throws Exception {
        CAPTCHAImageGenerator lib = new CAPTCHAImageGenerator();
        Color end = ColorGenerator.generateRandomColor(null), start = ColorGenerator.generateRandomColor(end);
        BufferedImage image = new BufferedImage(W, H, BufferedImage.TYPE_BYTE_INDEXED);
        Graphics2D g = image.createGraphics();
        GRADIENT.invoke(null, g, W, H, start, end);
        g.fillRect(0, 0, W, H);
        g.setColor(Color.black);
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        new TextLayout(j.text, j.font, g.getFontRenderContext()).draw(g, 50, 60);
        NOISE.invoke(lib, g, W, H, start, end);
        BORDERS.invoke(lib, g, W, H);
        ImageIO.write(image, "png", out.resolve(j.name + ".png").toFile());
    }

    public static void main(String[] a) throws Exception {
        int n = Integer.parseInt(a[0]);
        Path out = Files.createDirectories(Paths.get(a[1]));
        double cut = Double.parseDouble(a[2]), doubles = Double.parseDouble(a[3]), extremes = Double.parseDouble(a[4]);
        Random r = new Random(Long.parseLong(a[5]));
        List<Font> fonts = new ArrayList<>();
        List<Boolean> serif = new ArrayList<>();
        List<Double> vary = new ArrayList<>();
        NavigableMap<Double, Integer> pick = new TreeMap<>();
        double total = 0;
        for (String line : Files.readAllLines(Paths.get(a[6]))) {
            String[] p = line.split("\t");
            Font f = Font.createFont(Font.TRUETYPE_FONT, new File(p[2])).deriveFont(60f);
            pick.put(total, fonts.size());
            total += Double.parseDouble(p[0]);
            fonts.add(f);
            serif.add(serifI(f));
            vary.add(Double.parseDouble(p[1]));
        }
        Set<String> used = new HashSet<>();
        for (int i = 7; i < a.length; i++)
            try (Stream<Path> s = Files.list(Paths.get(a[i]))) { s.forEach(p -> used.add(key(p))); }
        List<Job> jobs = new ArrayList<>();
        boolean wantCut = r.nextDouble() < cut;
        int length = wantCut ? 6 : 5 + r.nextInt(2);
        while (jobs.size() < n) {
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
            int k = pick.floorEntry(r.nextDouble() * total).getValue();
            if (serif.get(k) && t.indexOf('I') >= 0) continue;
            // Small size and width changes stand in for fonts that are not in the list.
            double v = vary.get(k), size = 1 + v * (2 * r.nextDouble() - 1), stretch = 1 + v * (2 * r.nextDouble() - 1);
            Font f = fonts.get(k).deriveFont(AffineTransform.getScaleInstance(size * stretch, size));
            String name = readable(t, f);
            if (name == null || name.endsWith("_") != wantCut) continue;
            if (used.add(name.toLowerCase(Locale.ROOT))) {
                jobs.add(new Job(t, f, name));
                wantCut = r.nextDouble() < cut;
                length = wantCut ? 6 : 5 + r.nextInt(2);
            }
        }
        jobs.parallelStream().forEach(j -> {
            try { draw(j, out); } catch (Exception e) { throw new RuntimeException(j.text, e); }
        });
    }
}
