# Context-Aware Text Chinese Analysis Tool (CatCat)

The more logical title might be "Context-Aware Chinese Text Analysis Tool", however, this way the acronym is CatCat, which sounds cool, and I have two cats.

This is my [EAS307: Digitally Detecting the Strange](https://registrar.princeton.edu/course-offerings/course-details?term=1262&courseid=017831) final project, made as something to alleviate some of the limitations of current text processing tools such as [Voyant Tools](https://voyant-tools.org/). These text processing tools are "dumb," as in they do not make use of any of the modern day text processing techniques available. Specifically, this project seeks to process words *in the context in which they live*.

For example, these two sentences:

> I like my steak rare.

> Diamonds are rare to find!

Both use the word "rare," however the word means two completely different things based on their context. Current tools will treat each instance of a word uniformly without regard for their context, however by this example the problem of doing this can be understood. This project seeks to explore the options of text processing using the context where they live.

# Results

Running this code for all stories in *Strange Tales from a Chinese Studio* on the word "fox". 

```
$ cargo run
   Compiling eas-final v0.1.0 (/home/jon/rust/eas-final)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 3.07s
     Running `target/debug/eas-final`
Parsing & tokenizing 105 stories...
Finding word context vectors in stories for token_id = 4419...
Computing distance scores using cosine similarity to mean...
Story #40: score -> 0.907424796515914, base text -> on his own, and he was possessed by a fox - spirit. he fell ill and started to waste
Story #67: score -> 0.9056803942195525, base text -> . the steward knew now that it must be a fox - spirit. he went back to his bed and
Story #35: score -> 0.9025176090503237, base text -> strange about him that betrayed him at once as a fox - spirit. after a little while, he climbed
Story #73: score -> 0.901411511883806, base text -> the old man. ‘ in truth i am a fox - spirit. i have heard of you as a
Story #40: score -> 0.8992931885923462, base text -> the truth. ‘ i am the daughter of a fox. when my fox - mother went away, she
... many lines truncated ...
Story #54: score -> 0.7722185201962058, base text -> her! it's that slut of a fox putting ideas into your head! you must break with
Story #54: score -> 0.7661742561257292, base text -> swallow herself was never able to conceive. foxy was highly intelligent, but he was always a
Story #61: score -> 0.7661084845338402, base text -> sign up outside his door inscribed with the words ‘ fox control ’, and made a living that way.
Story #54: score -> 0.746770868546164, base text -> for her friend. the years went by, and foxy grew into a young man. he succeeded in
Story #73: score -> 0.7449208241431221, base text -> . ‘ my name is hu yangzhen – fox the taoist adept, ’ answered the old man
Story #87: score -> 0.6552037639025017, base text -> zhou the third, who turned out to be another foxy - looking fellow with bristly moust
```

The "score" in the above output is the cosine similarity from the mean to the context-aware embedding of the first instance of the token "fox" in the base text. The most common usage of the token "fox" floats up to the top, which is about fox-spirits and common fox-spirit themes that emerge throughout Pu Songling's stories. The lowest scoring embeddings serve as a source of investigation for researchers looking for unique and different usages of certain topics in corpuses of text.

In this example, the lowest scoring "fox" tokens are about something completely other than fox-spirits, which is the dominant idea that comes up when considering foxes in Pu Songling's stories. The software dreges up a character named "foxy", a character named "hu yangzhen-fox", and a door that has inscribed in it "fox control". All of these examples make me confident that the software is working properly because these are completely unrelated to the common narrative of foxes in Pu Songling's stories.

# Explanation

## Computing Context-Aware Embeddings for Specific Words

Words can be encoded into a high-dimensional vector space which represents their semantic meaning. In this space, the words "good" and "great" are nearby to each other, "cat" and "dog" are nearby, and "squash" and "zucchini" as well. Words that are found in similar contexts end up near each other when encoding into this space. Interestingly, operations can also be done on words in this vector space. For example, the vector (aka embedding) for the word "king" minus the vector for "leader" gives something around the vector for "man".

Similarly, we can encode words including their contexts into a high-dimensional vector space. For this, I used a BERT (Bidirectional Encoder Representations from Transformers) model to compute these vectors. Specifically, I used DistilBERT (downloaded from https://huggingface.co/distilbert-base-uncased/resolve/main/rust_model.ot), which is a smaller version of a full BERT model which will be faster and more practical to run on a laptop. 

BERT models accept a piece of text and return a 768-dimensional vector for each token (token roughly means word) in the text, which is the words spot in the vector-space with context considered.

## Using the Context-Aware Embeddings

At first, I tried to use principal component analysis (PCA) to compress the entire 768-dimensional vector space into a single dimension, however, this did a poor job of preserving the semantic meaning like I wanted, and it was difficult to interpret. Next, I tried using mean-centered cosine similarity, which works much better. 

Essentially, the way that this worked was it found the mean of all of the context-aware word embeddings for a given word, and then using cosine similarity it computes the distance from the mean to the context-aware embedding and sorts the embeddings from closest -> furthest. This gives some interesting properties of showing the most unique contexts as the furthest and the most common contexts as the nearest. These two properties are rich sources of analysis for corpuses of text since it acts as an extremely smart search tool to give you the most common ideas and themes centered around a word by looking at the word's context found close to the mean, and it allows you to identify the places where a certain topic might come up in a strange, atypical way by looking at the word's context found furthest from the mean.

A problem with this approach, along with any approach to squashing 768 dimensions down into a single dimension, is that much information is lost. For example, one difficulty with looking at the results of these context-aware embeddings is that I had originally hoped that the order from closest -> futherest would naturally place together semantically similar contexts in the ordering. However, if the embeddings are each in opposite directions of each other for the same magnitude, they would end up next to each other in the results list, however they have completely different meanings. 

I think exploring options of 2D or 3D visualizations could work as well as the current one-dimentional approach that I've used here, but any option of compressing down the raw embeddings into a meaningful interpretation come with trade-offs. 

## Known Issues & Limitations

### Model Issues

There are two issues with the DistilBERT model used for this project. One issue is that the model was not trained on ancient Chinese texts, but rather modern English content. This means that the model is not perfectly attuned to the nuances of Chinese texts. This also means that translations must be used over the ancient Chinese texts themselves because the model only works (well) with English inputs, so additional information is lost in the process of translating. 

The second main issue with the DistilBERT model is that the encodings are not as percise as they could be, since DistilBERT is a smaller version of the full BERT model. This is a tradeoff between computation time and accuracy. 

A final issue not necessarily related to the model is the data that is getting fed. The text fragments extracted are imperfect. Different size chunks or different truncation strategies (e.g. at sentence barriers) should be investigated.

### Results Interpretation Limitation

There is a limitation in how the results can be interpreted. Ideally, any words that come in similar contexts would be grouped together. This might work by using a different scoring approach of k-means clustering where all of the embeddings in the vector space are grouped together by which appear nearest to each other, giving a much more clear interpretation. This approach also has its limitations, however, since the amount of clusters, k, must be manually specified. A proper k value can be difficult to determine for a large corpus.

Currently, anything about similar context is lost since the code measures distance from a mean point. The issue with this is that two embeddings which are in complete opposite directions but of the same magnitude distance from the mean will end up scoring the same, despite the embeddings having totally different meanings. An idea might be to use PCA to reduce the space down to three dimensions, map the result to RGB, and then output the words using its corresponding mapping color, so it would be clear that more similar color words are closer together in the vector space.

## Usage

First install the repo:

```
$ git clone git@github.com:JonPizza/catcat.git
```

Next, download the DistilBERT model:

```
$ wget https://huggingface.co/distilbert-base-uncased/resolve/main/rust_model.ot
```

And then, move into the directory and run:

```
$ cd catcat/ && cargo run
```

Done! Configure the target token by editing the `main.rs` file. The token's id will correspond to its line in the `vocab.txt` file minus one (since line one would be index zero).

This project depends on `rust-bert`. By default, `rust-bert` will use the CPU to run the models, which is not particuarly fast. To get back answers quickly, see the [rust-bert README](https://github.com/guillaume-be/rust-bert?tab=readme-ov-file#manual-installation-recommended)'s manual Pytorch installation instructions, which will allow you to use CUDA as your compute platform. Using GPU compute instead of CPU compute should be several times faster, however on small datasets (i.e. just Pu Songling's stories) the CPU works just fine. You may also need to change the device type specified in `ContextualEmbedder` (`src/story_parser/embedder.rs`). 

## AI Use Disclosure

AI was used for parts of this project. The major pieces of code and the project structure were written by myself, however Claude Code and Claude helped to debug and write the similarity metric. I also used Claude to parse an `.epub` file which contained Pu Songling's *Strange Tales from a Chinese Studio* into the `data/` directory. AI was not the main driver in building this project, but rather to assist with certain parts that were small, well-defined subtasks, and debugging. Its major advantage was quickly testing different strategies of sorting the embeddings without needing to dive deep into the implementation details.

- [Claude Conversation Thread #1 - Debugging](https://claude.ai/share/7332b4f1-1921-41b3-bc6b-e21b93525b92)
- [Claude Conversation Thread #2 - ePub Extraction](https://claude.ai/share/a0d03708-b0fd-417e-8a74-5a2f03a950df)
- Claude Code conversation can be seen at `claude-code/log.txt`

## Citations

- [Google Colab Notebook - BERT-For-Humanists](https://colab.research.google.com/drive/1r_eoi8CMea_a3YjWC1M4EmTqKMGVMbzQ?usp=sharing)
- Pu Songling's *Strange Tales from a Chinese Studio*

Big thanks to [Professor Vierthaler](https://www.pvierth.com/) for the feedback and support on this project!