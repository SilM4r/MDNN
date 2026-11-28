using System;
using System.Collections.Generic;
using System.Linq;
using Xunit;
using MDNN;
using MDNN.Layers;
using MDNN.Activations;
using MDNN.Optimizers;
using MDNN.Losses;

namespace MDNN.Tests;

/// <summary>
/// <c>Backward(gradOutput) → gradInput</c>: the layer returns the correct gradient with respect
/// to its INPUT, checked numerically against input perturbation. This is the only place where
/// <c>Backward</c> is chained MANUALLY, outside <c>Gradient.RunBackward</c>; it is public API, so it
/// is worth keeping. The check is against numbers, not another code path, on purpose: two paths
/// that share code break alike (measured by mutation testing: an "old vs. new" suite here missed
/// 3 of 5 injected backward bugs).
/// </summary>
public class InputGradientTests
{
    /// <summary>∂L/∂output of the output layer; the same thing Gradient.RunBackward computes
    /// before passing it to the first Backward.</summary>
    private static double[] OutputGradient(NeuralNetwork model, Tensor output, Tensor target)
    {
        double[] d = new double[output.Data.Length];
        for (int i = 0; i < d.Length; i++)
            d[i] = model.Context.Loss.DerivativeOfLossFunction(output.Data[i], target.Data[i]);
        return d;
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.5)]      // dropout is REQUIRED: otherwise no delta is exactly zero
    [InlineData(0.8)]      // and the dropped-neuron branch in gradInput is never exercised
    public void Backward_returns_gradient_with_respect_to_input(double rate)
    {
        // ∂L/∂input is what Backward RETURNS. Dropout too, because without dropped neurons the
        // zero-delta branch never runs (measured: a dropout-free variant passed with continue/break
        // swapped in the gradInput accumulation).
        var x = new Tensor(new double[] { 0.5, -0.3, 0.8 });
        var target = new Tensor(new double[] { 0.2, -0.4, 0.7 });

        var model = new NeuralNetwork(new Dense(3, new Tanh()), new SGD(0.01), new MSE(), seed: 21);
        model.Layers.Add(new Dense(9, new Tanh(), dropout: rate));

        // Frozen mask: the numerical derivative must measure the SAME function every time.
        model.Context.IsTraining = true;
        model.GetResults(x);
        foreach (Dense d in model.Layers.Layers.Cast<Dense>())
            d.FreezeDropoutMaskForTests = true;

        if (rate > 0)
        {
            double[] mask = ((Dense)model.Layers.Layers[0]).DropoutMaskForTests!;
            Assert.Contains(mask, m => m == 0.0);   // sanity check: something is actually dropped
        }

        Tensor output = model.GetResults(x);

        var layers = model.Layers.Layers;
        var grad = new Tensor(OutputGradient(model, output, target));
        for (int i = layers.Count - 1; i >= 0; i--)
            grad = layers[i].Backward(grad);

        double[] analytic = grad.Data;

        for (int j = 0; j < x.Data.Length; j++)
        {
            double orig = x.Data[j];
            const double eps = 1e-6;

            x.Data[j] = orig + eps;
            double lossPlus = model.Loss.CalculateAndGetLoss(model.GetResults(x).Data, target.Data);
            x.Data[j] = orig - eps;
            double lossMinus = model.Loss.CalculateAndGetLoss(model.GetResults(x).Data, target.Data);
            x.Data[j] = orig;

            double numeric = (lossPlus - lossMinus) / (2 * eps);
            Assert.True(Numeric.RelErr(analytic[j], numeric) < 1e-5,
                $"∂L/∂input[{j}]: analytic {analytic[j]:G17}, numeric {numeric:G17}");
        }
    }

    /// <summary>`computeInputGradient: false` must return an EMPTY tensor for every layer.</summary>
    /// <remarks>
    /// The documented contract (Layer.cs): an EMPTY tensor, not a meaningless one, so a mistake fails
    /// on the length instead of silently giving a wrong result. Guards: RNN used to return zeros of
    /// the right length.</remarks>
    [Theory]
    [InlineData("dense")]
    [InlineData("conv")]
    [InlineData("maxpool")]
    [InlineData("rnn")]
    public void Backward_returns_an_empty_tensor_when_the_caller_does_not_want_the_input_gradient(string kind)
    {
        var x2d = new Tensor(new double[4, 4, 1]);
        var flat = new Tensor(new double[] { 0.5, -0.3 });

        (NeuralNetwork model, Tensor input) = kind switch
        {
            "conv" => (new NeuralNetwork(new Conv(2, 2, new Tanh(), "valid"), new SGD(0.01), new MSE(), seed: 5), x2d),
            "maxpool" => (new NeuralNetwork(new MaxPool(2), new SGD(0.01), new MSE(), seed: 5), x2d),
            "rnn" => (new NeuralNetwork(new RNN(3, new Tanh()), new SGD(0.01), new MSE(), seed: 5), flat),
            _ => (new NeuralNetwork(new Dense(3, new Tanh()), new SGD(0.01), new MSE(), seed: 5), flat),
        };

        Tensor output = model.GetResults(input);
        Layer layer = model.Layers.Layers[0];

        Tensor gradInput = layer.Backward(
            new Tensor(new double[output.Data.Length]), computeInputGradient: false);

        Assert.Empty(gradInput.Data);
    }
}
