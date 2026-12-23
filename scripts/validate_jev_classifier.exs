# Run from the feature checkout after compiling the real NIF. Model paths are
# positional arguments; this script makes no downloads and uses no credentials.
[model_path, head_path, output_path | _] = System.argv()

{:ok, classifier} =
  ExLLama.load_classifier(model_path, head_path,
    model_id: "akhilaaa3/Jev-Omni",
    model_options: [n_gpu_layers: 99],
    context_options: [n_ctx: 2048, n_batch: 256, n_ubatch: 256]
  )

cases = [
  {"meeting", "The meeting starts at 10 AM. It is now 9 AM.", "Has the meeting started?",
   ["Yes", "No"]},
  {"refund", "Please refund my subscription payment.", "What is the customer asking for?",
   ["A refund", "Technical help", "A new account"]},
  {"neutral", "The sky is blue.", "Does this sentence express anger?", ["Yes", "No"]}
]

reports =
  Enum.map(cases, fn {id, input, instructions, choices} ->
    request = %GenAI.Classifier.Request{
      input: input,
      model: ExLLama.Classifier.model(classifier),
      questions: [
        %GenAI.Classifier.Question{id: id, instructions: instructions, choices: choices}
      ]
    }

    {:ok, result} = ExLLama.classify(classifier, request)
    [answer] = result.answers

    %{
      id: id,
      options: choices,
      index: answer.index,
      distribution: answer.distribution,
      selected_probability: answer.selected_probability,
      duration_us: result.duration
    }
  end)

File.write!(
  output_path,
  Jason.encode!(%{metadata: classifier.metadata, cases: reports}, pretty: true)
)

IO.puts("Real native classifier validation saved: #{output_path}")
