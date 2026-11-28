using MDNN.Activations;

namespace MDNN.Activations
{
    /// <summary>
    /// Base class for activation functions. For a custom activation derive from
    /// <see cref="ElementwiseActivationFunction"/> (applied to each value) or
    /// <see cref="LayerActivationFunction"/> (applied to the whole layer output) rather than from this class.
    /// </summary>
    /// <remarks>
    /// One instance is shared by all neurons of a layer and by the replicas of parallel training,
    /// so an activation must hold no mutable state. A custom activation is restored on load by its
    /// <see cref="Name"/>: pass an instance to <c>NeuralNetwork.LoadModel(path, activations: [...])</c>.
    /// </remarks>
    public abstract class ActivationFunction
    {
        /// <summary>
        /// Name stored in the model file. Built-in activations are recreated from it on load; a custom
        /// one is matched against the instances passed to <c>LoadModel</c>, so the name must be unique.
        /// </summary>
        public abstract string Name { get; }
        /// <summary>
        /// Applies the activation to a single pre-activation value.
        /// </summary>
        public abstract double Apply(double value);
        /// <summary>
        /// Derivative of the activation at <paramref name="value"/>, the pre-activation input
        /// (not the output of <see cref="Apply"/>).
        /// </summary>
        public abstract double Derivative(double value);
        /// <summary>
        /// True if the activation acts on the whole layer at once (e.g. softmax) rather than element-wise.
        /// </summary>
        public abstract bool AppliesToLayer { get; }

        // Activation by the name stored in the model file. An unknown name is an error, not a fallback
        // to Linear: the model would load and silently predict with a different function than it was
        // trained with. A full type name ("MDNN.Activations.ReLU", as older files store a Conv layer's
        // activation) is shortened to the class name.
        //
        // `custom` = instances passed to LoadModel(…, activations: […]), looked up first by Name, so a
        // custom activation can also stand in for a built-in one. The instance itself is shared by every
        // layer with that name — an activation holds no state.
        internal static ActivationFunction FromName(string? savedName, IReadOnlyList<ActivationFunction>? custom = null)
        {
            if (string.IsNullOrEmpty(savedName))
            {
                throw new ArgumentException("The model file is missing the name of a layer's activation function.");
            }

            string name = savedName;
            int lastDot = name.LastIndexOf('.');
            if (lastDot >= 0)
            {
                name = name.Substring(lastDot + 1);
            }

            if (custom != null)
            {
                // The exact name first: with "Swish" and "MyLib.Swish" in the list, a layer saved as
                // "MyLib.Swish" gets that one whatever the order; the short name is for older Conv files.
                foreach (ActivationFunction activation in custom)
                {
                    if (activation.Name == savedName) return activation;
                }

                foreach (ActivationFunction activation in custom)
                {
                    if (activation.Name == name) return activation;
                }
            }

            switch (name.ToLowerInvariant())
            {
                case "linear":
                    return new Linear();
                case "sigmoid":
                    return new Sigmoid();
                case "tanh":
                    return new Tanh();
                case "relu":
                    return new ReLU();
                case "leakyrelu":
                case "leak_relu":   // the name older model files store for LeakyReLU
                    return new LeakyReLU();
                case "softmax":
                    return new Softmax();
                default:
                    throw new ArgumentException(
                        $"Activation function '{savedName}' is not built in, so loading cannot create it by name. " +
                        "Pass an instance: NeuralNetwork.LoadModel(path, activations: [new …()]) — its Name " +
                        $"must be '{name}'.");
            }
        }

        // The `activations` argument of LoadModel: no nulls, and no two with the same name — which one
        // a layer got would then depend on the order of the list.
        internal static IReadOnlyList<ActivationFunction>? RequireDistinctNames(IEnumerable<ActivationFunction>? activations, string paramName)
        {
            if (activations == null)
            {
                return null;
            }

            List<ActivationFunction> list = activations.ToList();
            var names = new HashSet<string>();

            for (int i = 0; i < list.Count; i++)
            {
                if (list[i] == null)
                {
                    throw new ArgumentException($"Activation {i + 1} in the list is null.", paramName);
                }

                if (!names.Add(list[i].Name))
                {
                    throw new ArgumentException(
                        $"Two activations in the list have the name '{list[i].Name}' — the name in the file " +
                        "could not tell which one a layer should get.", paramName);
                }
            }

            return list;
        }

    }
}
