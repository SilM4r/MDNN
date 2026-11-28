namespace MDNN.Layers
{
    /// <summary>
    /// Base class of layers built from <see cref="Neuron"/> objects (Dense, RNN).
    /// </summary>
    public abstract class NeuronLayer : Layer
    {
        /// <summary>Neurons of the layer, each holding its own weights, bias and optimizer state.
        /// Empty until the layer is built.</summary>
        abstract public List<Neuron> Neurons { get; }

        /// <summary>Number of neurons the layer has (or will have once it is built) — the size of its output.
        /// 0 only for an output layer whose size comes from the targets and is not known yet (<see cref="Dense.FromTargets"/>).</summary>
        public int NeuronCount { get; protected set; }

        // Shared by Dense and RNN: the replica shares weights by reference, so only the bias is copied.
        internal override void SyncReplica(Layer replica)
        {
            List<Neuron> replicaNeurons = ((NeuronLayer)replica).Neurons;
            for (int i = 0; i < Neurons.Count; i++)
            {
                replicaNeurons[i].SyncBiasFrom(Neurons[i]);
            }
        }

        internal override void ReplaceOptimizer(MDNN.Optimizers.Optimizer prototype)
        {
            foreach (Neuron neuron in Neurons)
            {
                neuron.Optimizer = prototype.CreateFresh();
            }
        }

        internal override void TakeGradientsFrom(Layer replica)
        {
            List<Neuron> replicaNeurons = ((NeuronLayer)replica).Neurons;
            for (int i = 0; i < Neurons.Count; i++)
            {
                Neurons[i].TakeGradientsFrom(replicaNeurons[i]);
            }
        }

        internal override void CopyGradientsFrom(Layer source)
        {
            List<Neuron> sourceNeurons = ((NeuronLayer)source).Neurons;
            for (int i = 0; i < Neurons.Count; i++)
            {
                Neurons[i].CopyGradientsFrom(sourceNeurons[i]);
            }
        }
    }
}
