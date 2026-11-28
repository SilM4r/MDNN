
namespace MDNN.Activations
{
    /// <summary>
    /// Logistic sigmoid: <c>1 / (1 + e^−x)</c>.
    /// </summary>
    public class Sigmoid : ElementwiseActivationFunction
    {

        /// <inheritdoc/>
        public override string Name
        {
            get { return "Sigmoid"; }
        }
        /// <inheritdoc/>
        public override double Apply(double value)
        {
            return 1.0 / (1.0 + Math.Exp(-value));
        }

        /// <inheritdoc/>
        public override double Derivative(double value)
        {
            // σ'(x) = σ(x)·(1 − σ(x)), so Math.Exp runs once per call.
            double s = Apply(value);
            return s * (1 - s);
        }
    }
}
