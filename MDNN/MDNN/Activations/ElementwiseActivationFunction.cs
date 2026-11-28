namespace MDNN.Activations
{
    /// <summary>
    /// Base class for activations applied to each value independently; a custom one overrides
    /// <see cref="ActivationFunction.Name"/>, <see cref="ActivationFunction.Apply"/> and <see cref="ActivationFunction.Derivative"/>.
    /// </summary>
    public abstract class ElementwiseActivationFunction: ActivationFunction
    {
        /// <inheritdoc/>
        public override bool AppliesToLayer => false;

    }
}
