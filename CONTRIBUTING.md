# Contributing

The project is finished, so no new features are planned. Issues are read, and small pull requests are welcome.

To set up the code, follow [Install](README.md#install) in the README. It needs an NVIDIA GPU with 16 GB of memory and access to Meta Llama 3 on Hugging Face.

Before a pull request, check that every file parses:

```
python -m compileall -q face speech
```

The tests in `speech/test/` need the downloaded language models, and some need a Neo4j database.
