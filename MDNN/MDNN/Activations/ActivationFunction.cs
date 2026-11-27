using MDNN.Activations;

namespace MDNN.Activations
{
    /// <summary>
    /// Base class for activation functions.
    /// </summary>
    public abstract class ActivationFunction
    {
        /// <summary>
        /// Name used in the model file; built-in activations are reconstructed from it on load.
        /// </summary>
        public abstract string Name { get; }
        /// <summary>
        /// Applies the activation to a single value.
        /// </summary>
        public abstract double Apply(double value);
        /// <summary>
        /// Derivative of the activation at <paramref name="value"/> (the pre-activation input).
        /// </summary>
        public abstract double Derivative(double value);
        /// <summary>
        /// True if the activation acts on the whole layer at once (e.g. softmax) rather than element-wise.
        /// </summary>
        public abstract bool AppliesToLayer { get; }

        // Activation by the name stored in the model file.
        //
        // Previously anything unknown silently fell back to `default: return new Linear()`. A custom
        // activation thus became linear after loading, and so did old files with a Conv layer, which
        // saved the name via ToString(), i.e. the full type name "MDNN.Activations.ReLU". The model
        // loaded without error and predicted with a different function than it was trained with.
        //
        // Now the full type name is shortened to the class name (so old Conv files load CORRECTLY,
        // not as linear) and an unknown name is an error, not Linear.
        //
        // `custom` = instances the caller passed (LoadModel(…, activations: […])); they are looked up
        // first, by their Name, so a custom activation loads and can also stand in for a built-in one.
        // The instance itself is used, by every layer that has that name — an activation holds no state.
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
                // the exact name first: with "Swish" and "MyLib.Swish" in the list, a layer saved as
                // "MyLib.Swish" gets that one whatever the order; the short name is for old Conv files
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
                case "leak_relu":   // name used by files saved before the rename to LeakyReLU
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
