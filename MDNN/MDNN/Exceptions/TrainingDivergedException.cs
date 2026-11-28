// Namespace `MDNN` (root), not `MDNN.Exceptions`, on purpose: the folder organizes the source, the
// namespace is the caller's API. Whoever catches this already has `using MDNN;` (for NeuralNetwork),
// and it matches the BCL (`FileNotFoundException` is in `System.IO`, not `System.IO.Exceptions`).
namespace MDNN
{
    // An exception rather than ending the process: a supervising tool (an AutoML runner, a CI script)
    // can catch it and move on to the next candidate; everyone else gets a normal stack trace.
    /// <summary>
    /// Thrown when training diverges: the loss is NaN or infinite, so further steps would only
    /// propagate garbage and the weights are unusable.
    /// </summary>
    public class TrainingDivergedException : Exception
    {
        /// <summary>
        /// The epoch in which the divergence was first detected.
        /// </summary>
        public uint Epoch { get; }

        /// <summary>
        /// The loss value that revealed the divergence (NaN or ±∞).
        /// </summary>
        public double Loss { get; }

        /// <summary>
        /// Creates the exception for the given epoch and loss value.
        /// </summary>
        /// <param name="epoch">Epoch in which the divergence was detected.</param>
        /// <param name="loss">The diverged loss value.</param>
        public TrainingDivergedException(uint epoch, double loss)
            : base($"Training diverged in epoch {epoch}: loss = {loss}. " +
                   "The network output is too large or too small — try a lower learning rate, " +
                   "a different weight initialization or normalized inputs.")
        {
            Epoch = epoch;
            Loss = loss;
        }
    }
}
