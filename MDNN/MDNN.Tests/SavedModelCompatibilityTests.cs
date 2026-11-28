using System.Text.Json;
using MDNN;

namespace MDNN.Tests;

/// <summary>
/// Models saved by an EARLIER published version must keep loading and give the same predictions,
/// right after loading and after one more training step (which uses the saved optimizer state).
/// Fixtures/v2.0.0 (MLP, CNN, RNN; Adam, Momentum, SGD) come from tools/saved_model_fixtures.
/// Tolerance is a relative 1e-12, not bit for bit: Math.Exp and Math.Tanh on Linux x64 differ from
/// macOS and Windows in the last bit (measured in CI: 1–3 ulp in Softmax and Tanh), while a file
/// read wrongly changes the results by orders of magnitude more.
/// </summary>
public class SavedModelCompatibilityTests
{
    private sealed record Expected(
        int[] InputShape, bool Sequence, double[][] Probes,
        double[] StepInput, double[] StepTarget, double[] AfterLoad, double[] AfterStep);

    private static string FixturePath(string name) =>
        Path.Combine(AppContext.BaseDirectory, "Fixtures", "v2.0.0", name + ".json");

    private static Expected LoadExpected(string name) =>
        JsonSerializer.Deserialize<Expected>(File.ReadAllText(FixturePath(name + ".expected")))!;

    private const double RelativeTolerance = 1e-12;

    private static void AssertSame(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double allowed = RelativeTolerance * Math.Max(1.0, Math.Abs(expected[i]));
            Assert.True(Math.Abs(expected[i] - actual[i]) <= allowed,
                $"Value {i}: expected {expected[i]:R}, actual {actual[i]:R}.");
        }
    }

    private static double[] Predict(NeuralNetwork model, Expected expected)
    {
        if (expected.Sequence) model.ResetSequence();

        return expected.Probes
            .SelectMany(probe => (double[])model.GetResults(new Tensor(probe, expected.InputShape)).Data.Clone())
            .ToArray();
    }

    [Theory]
    [InlineData("mlp_adam_ce")]
    [InlineData("cnn_adam_ce")]
    [InlineData("rnn_momentum_mse")]
    [InlineData("mlp_sgd_sigmoid_mse")]
    public void A_model_saved_by_version_2_loads_and_predicts_the_same(string name)
    {
        Expected expected = LoadExpected(name);

        NeuralNetwork model = NeuralNetwork.LoadModel(FixturePath(name));

        AssertSame(expected.AfterLoad, Predict(model, expected));
    }

    [Theory]
    [InlineData("mlp_adam_ce")]
    [InlineData("cnn_adam_ce")]
    [InlineData("rnn_momentum_mse")]
    [InlineData("mlp_sgd_sigmoid_mse")]
    public void A_model_saved_by_version_2_continues_training_from_its_saved_optimizer_state(string name)
    {
        Expected expected = LoadExpected(name);
        NeuralNetwork model = NeuralNetwork.LoadModel(FixturePath(name));
        Predict(model, expected);   // the same calls as when the expected values were computed (RNN state)

        model.Train.Fit(new Tensor(expected.StepInput, expected.InputShape),
                        new Tensor(expected.StepTarget, new[] { expected.StepTarget.Length }));
        model.Train.UpdateParams();

        AssertSame(expected.AfterStep, Predict(model, expected));
    }
}
