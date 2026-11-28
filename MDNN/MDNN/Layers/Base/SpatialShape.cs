namespace MDNN.Layers
{
    /// <summary>
    /// How an input shape becomes <c>[height, width, channels]</c> — shared by the layers
    /// that work spatially (<see cref="MDNN.Layers.Conv"/>, <see cref="MDNN.Layers.MaxPool"/>).
    /// </summary>
    /// <remarks>
    /// One place for both callers — wiring the chain and <c>FeedForward</c> on every pass — so the
    /// two cannot disagree about which shapes a layer accepts.
    /// </remarks>
    internal static class SpatialShape
    {
        /// <summary>Converts a shape to <c>[h,w,c]</c>. ALWAYS returns a new array — a layer must not
        /// hold a reference to its neighbour's shape, which may be recomputed underneath it.</summary>
        public static int[] Normalize(int[] shape, string layerName)
        {
            if (shape == null || shape.Length == 0)
            {
                throw new ArgumentException($"{layerName}: the input shape is empty.");
            }

            switch (shape.Length)
            {
                case 3:
                    return new int[] { shape[0], shape[1], shape[2] };

                case 2:
                    // 2D image without a channel dimension → one channel
                    return new int[] { shape[0], shape[1], 1 };

                case 1:
                    (int rows, int cols) = Factorize(shape[0], layerName);
                    return new int[] { rows, cols, 1 };

                default:
                    throw new ArgumentException(
                        $"{layerName} accepts input as [height,width,channels], [height,width] or a flat " +
                        $"vector, but got a {shape.Length}-dimensional shape [{Describe(shape)}].");
            }
        }

        /// <summary>Factorizes a flat vector length into 2D.</summary>
        /// <remarks>
        /// This is a GUESS, not information: 784 gives 28×28, but 600 gives 25×24 even though
        /// the user may have meant 20×30, and RGB 28×28×3 (2352) is factorized as 49×48.
        /// Deliberately not made smarter — the proper fix is an API to declare the input shape
        /// explicitly, not better guessing.
        /// </remarks>
        public static (int rows, int cols) Factorize(int count, string layerName)
        {
            if (count <= 0)
            {
                throw new ArgumentException(
                    $"{layerName}: a flat input must have at least one element, got {count}.");
            }

            int rows = (int)Math.Ceiling(Math.Sqrt(count));

            while (count % rows != 0)
            {
                rows++;
            }

            return (rows, count / rows);
        }

        /// <summary>Checks that the incoming input matches the shape the layer is BUILT for,
        /// and returns it normalized.</summary>
        /// <remarks>
        /// A layer is built once — on the first pass, left to right through the whole chain — and
        /// its shapes are fixed from then on; it preallocates its input buffer from them. Without this
        /// check a smaller input would overwrite only its corner and the rest of the buffer would keep
        /// the previous sample (silently stale numbers), and a larger one would crash with
        /// <c>IndexOutOfRange</c> deep in the copy loop, without mentioning shapes.
        /// </remarks>
        public static int[] RequireBuiltShape(int[] incoming, int[] built, string layerName)
        {
            if (built.Length != 3 || built[0] <= 0)
            {
                throw new InvalidOperationException(
                    $"{layerName} is not built yet. Add the layer to a model " +
                    "and let the first pass build it, or call Build(inputShape) yourself.");
            }

            int[] normalized = Normalize(incoming, layerName);

            if (!SameAs(normalized, built))
            {
                string from = SameAs(normalized, incoming)
                    ? ""
                    : $" (from shape [{Describe(incoming)}])";

                throw new ArgumentException(
                    $"{layerName} is built for input {Describe(built)}, but got " +
                    $"{Describe(normalized)}{from}. {MDNN.Layers.Layer.ShapeChangeHint}");
            }

            return normalized;
        }

        public static bool SameAs(int[] a, int[] b)
        {
            if (a.Length != b.Length)
            {
                return false;
            }

            for (int i = 0; i < a.Length; i++)
            {
                if (a[i] != b[i])
                {
                    return false;
                }
            }

            return true;
        }

        /// <summary>Formats a shape for an error message: <c>4×4×1</c>.</summary>
        public static string Describe(int[] shape) => string.Join("×", shape);
    }
}
