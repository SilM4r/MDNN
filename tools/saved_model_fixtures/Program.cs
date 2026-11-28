using System.Text.Json;
using MDNN;
using MDNN.Activations;
using MDNN.Layers;
using MDNN.Losses;
using MDNN.Optimizers;

// Fixtures for SavedModelCompatibilityTests: model files saved by a PUBLISHED version of the
// library, plus the predictions that version gives for them — right after loading and after one
// more training step (which uses the saved optimizer state).
//
// Built against the library at a release tag, not against the working copy:
//
//   git worktree add /tmp/mdnn-v2 v2.0.0
//   dotnet run -c Release --project tools/saved_model_fixtures \
//       -p:MdnnPath=/tmp/mdnn-v2/MDNN/MDNN/MDNN.csproj -- MDNN/MDNN.Tests/Fixtures/v2.0.0
//   git worktree remove /tmp/mdnn-v2
//
// Uses only API that exists in every version since 2.0.0, so the same program serves later releases.
string outDir = args[0];
Directory.CreateDirectory(outDir);
Console.SetOut(TextWriter.Null);

double[] Vec(Random r, int n) => Enumerable.Range(0, n).Select(_ => r.NextDouble() * 2 - 1).ToArray();
double[,,] Img(Random r)
{
    var a = new double[6, 6, 1];
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) a[i, j, 0] = r.NextDouble();
    return a;
}
double[] OneHot(int k, int n) { var t = new double[n]; t[k] = 1; return t; }

void Step(NeuralNetwork m, Array x, Array y) { m.Train.Fit(new Tensor(x), new Tensor(y)); m.Train.UpdateParams(); }
double[] Predict(NeuralNetwork m, Array[] probes, bool sequence)
{
    if (sequence) m.ResetSequence();
    return probes.SelectMany(p => (double[])m.GetResults(new Tensor(p)).Data.Clone()).ToArray();
}

void Case(string name, Func<NeuralNetwork> create, Func<Random, (Array x, Array y)> sample, Array[] probes, bool sequence)
{
    var data = new Random(7);
    var model = create();
    for (int i = 0; i < 20; i++) { var (x, y) = sample(data); Step(model, x, y); }
    string file = Path.Combine(outDir, name + ".json");
    model.SaveAsJson(file);

    var loaded = NeuralNetwork.LoadModel(file);
    double[] afterLoad = Predict(loaded, probes, sequence);
    var (sx, sy) = sample(data);
    Step(loaded, sx, sy);
    double[] afterStep = Predict(loaded, probes, sequence);

    var expected = new
    {
        InputShape = Enumerable.Range(0, sx.Rank).Select(sx.GetLength).ToArray(),
        Sequence = sequence,
        Probes = probes.Select(Flat).ToArray(),
        StepInput = Flat(sx), StepTarget = Flat(sy),
        AfterLoad = afterLoad, AfterStep = afterStep
    };
    File.WriteAllText(Path.Combine(outDir, name + ".expected.json"),
        JsonSerializer.Serialize(expected, new JsonSerializerOptions { WriteIndented = true }));
}

double[] Flat(Array a) => a.Cast<double>().ToArray();

var pr = new Random(99);

Case("mlp_adam_ce",
    () => { var m = new NeuralNetwork(new Dense(3, new Softmax()), new Adam(0.01), new CrossEntropy(), seed: 1);
            m.Layers.Add(new Dense(8, new ReLU())); m.Layers.Add(new Dense(5, new Tanh(), dropout: 0.0)); return m; },
    r => (Vec(r, 4), OneHot(r.Next(3), 3)),
    Enumerable.Range(0, 4).Select(_ => (Array)Vec(pr, 4)).ToArray(), false);

Case("cnn_adam_ce",
    () => { var m = new NeuralNetwork(new Dense(2, new Softmax()), new Adam(0.01), new CrossEntropy(), seed: 2);
            m.Layers.Add(new Conv(2, 3, new ReLU(), "same")); m.Layers.Add(new MaxPool(2)); m.Layers.Add(new Conv(3, 2, new LeakyReLU())); return m; },
    r => (Img(r), OneHot(r.Next(2), 2)),
    Enumerable.Range(0, 3).Select(_ => (Array)Img(pr)).ToArray(), false);

Case("rnn_momentum_mse",
    () => { var m = new NeuralNetwork(new Dense(1, new Linear()), new Momentum(0.01, 0.9), new MSE(), seed: 3);
            m.Layers.Add(new RNN(4, new Tanh())); return m; },
    r => (Vec(r, 2), Vec(r, 1)),
    Enumerable.Range(0, 5).Select(_ => (Array)Vec(pr, 2)).ToArray(), true);

Case("mlp_sgd_sigmoid_mse",
    () => { var m = new NeuralNetwork(new Dense(2, new Sigmoid()), new SGD(0.1), new MSE(), seed: 4);
            m.Layers.Add(new Dense(6, new LeakyReLU())); return m; },
    r => (Vec(r, 3), Vec(r, 2)),
    Enumerable.Range(0, 4).Select(_ => (Array)Vec(pr, 3)).ToArray(), false);
