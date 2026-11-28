namespace MDNN.Activations
{
    /// <summary>
    /// Base class for activations that act on the whole layer output at once (e.g. softmax).
    /// Only a Dense layer accepts one; Conv and RNN layers reject it.
    /// </summary>
    /// <remarks>
    /// <see cref="ActivationFunction.Apply"/> is still called per neuron, but its result is replaced by
    /// <see cref="ApplyToLayer"/>, so returning the value unchanged is enough.
    /// <see cref="ActivationFunction.Derivative"/> is not used: the backward pass goes through
    /// <see cref="BackwardForLayer"/>.
    /// </remarks>
    public abstract class LayerActivationFunction : ActivationFunction
    {
        /// <inheritdoc/>
        public override bool AppliesToLayer => true;

        /// <summary>
        /// Applies the activation to the whole vector of raw layer outputs.
        /// </summary>
        public abstract double[] ApplyToLayer(double[] values);

        // The full Jacobian product, not just its diagonal: ∂L/∂z_i = Σ_j (∂L/∂s_j)·J[j,i]. Using only
        // J[i,i] element-wise is wrong for softmax (measured: ~24 % gradient error for softmax+MSE).
        /// <summary>
        /// Backward pass for a layer-wide activation: given the raw layer outputs and the gradient from above
        /// (∂L/∂output), returns ∂L/∂raw_output.
        /// </summary>
        public abstract double[] BackwardForLayer(double[] rawOutput, double[] gradFromAbove);
    }
}
