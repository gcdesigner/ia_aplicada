import tf from "@tensorflow/tfjs-node";
import { comments } from "./data/comments.js";
import { offensiveWords } from "./data/offensive_words.js";

const MAX_LEN = 20; // tamanho máximo da frase
const EMBEDDING_DIM = 16;

function tokenize(text) {
  return text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^\w\s]/g, "")
    .split(/\s+/)
    .filter(Boolean);
}

// cria vocabulário indexado
function buildVocabulary(data) {
  const vocab = {};
  let index = 1; // 0 será usado para padding

  data.forEach(({ comment }) => {
    tokenize(comment).forEach((word) => {
      if (!vocab[word]) {
        vocab[word] = index++;
      }
    });
  });

  return vocab;
}

function textToSequence(text, vocab) {
  const tokens = tokenize(text);
  const sequence = tokens.map((word) => vocab[word] || 0);

  // padding
  if (sequence.length > MAX_LEN) {
    return sequence.slice(0, MAX_LEN);
  }

  return [...sequence, ...Array(MAX_LEN - sequence.length).fill(0)];
}

function createDataset(data, vocab) {
  const xs = [];
  const ys = [];

  data.forEach(({ comment, is_offensive }) => {
    xs.push(textToSequence(comment, vocab));
    ys.push([is_offensive ? 1 : 0]);
  });

  return {
    xs: tf.tensor2d(xs),
    ys: tf.tensor2d(ys),
  };
}

function createModel(vocabSize) {
  const model = tf.sequential();

  model.add(
    tf.layers.embedding({
      inputDim: vocabSize + 1, // +1 por causa do padding
      outputDim: EMBEDDING_DIM,
      inputLength: MAX_LEN,
    }),
  );

  model.add(
    tf.layers.lstm({
      units: 16,
    }),
  );

  model.add(
    tf.layers.dense({
      units: 1,
      activation: "sigmoid",
    }),
  );

  model.compile({
    optimizer: "adam",
    loss: "binaryCrossentropy",
    metrics: ["accuracy"],
  });

  return model;
}

async function train() {
  const vocab = buildVocabulary(comments);
  const { xs, ys } = createDataset(comments, vocab);

  const model = createModel(Object.keys(vocab).length);

  await model.fit(xs, ys, {
    epochs: 20,
    shuffle: true,
    verbose: 0,
  });

  return { model, vocab };
}

function predict(text, model, vocab) {
  const input = tf.tensor2d([textToSequence(text, vocab)]);
  const prediction = model.predict(input);
  return prediction.dataSync()[0];
}

const { model, vocab } = await train();

console.log("Teste ofensivo:", predict("Este conteúdo é idiota!", model, vocab));

console.log(
  "Teste não ofensivo:",
  predict("A melhor aula que ja assiti!", model, vocab),
);

// function vectorize(text, vocabulary) {
//   const tokens = tokenize(text);
//   return vocabulary.map((word) => (tokens.includes(word) ? 1 : 0));
// }

// function normalizeValue(value, min, max) {
//   return (value - min) / (max - min) || 1;
// }

// function hasOffensiveWord(text) {
//     const tokens = tokenize(text);
//     return offensiveWords.some(word => tokens.includes(word)) ? 1 : 0;
//   }

// // cria contexto
// function makeContext(data) {
//   const allWords = data.flatMap((comment) => tokenize(comment.comment));
//   const vocabulary = [...new Set(allWords)];

//   const rating = data.map((comment) => comment.rating);

//   const minRating = Math.min(...rating);
//   const maxRating = Math.max(...rating);

//   return {
//     vocabulary,
//     minRating,
//     maxRating,
//   };
// }

// function createModel(data, context) {
//   const { vocabulary, minRating, maxRating } = context;

//   const xs = [];
//   const ys = [];

//   data.forEach((comment) => {
//     const vectorizedCommentWords = vectorize(comment.comment, vocabulary);

//     const features = [
//         ...vectorizedCommentWords, // comment words
//         normalizeValue(comment.rating, minRating, maxRating),
//         hasOffensiveWord(comment.comment)
//     ];

//     xs.push(features);
//     ys.push([comment.is_offensive ? 1 : 0]);
//   });

//   return {
//     xs: tf.tensor2d(xs),
//     ys: tf.tensor2d(ys),
//   };
// }

// async function trainModel(xs, ys) {
//     const model = tf.sequential();

//     model.add(tf.layers.embedding({
//         inputDim: vocabSize,
//         outputDim: 16,
//         inputLength: maxSequenceLength
//       }));

//       model.add(tf.layers.lstm({ units: 16 }));

//       model.add(tf.layers.dense({
//         units: 1,
//         activation: "sigmoid"
//       }));

//     model.compile({
//       optimizer: tf.train.adam(0.001),
//       loss: "binaryCrossentropy",
//       metrics: ["accuracy"],
//     });

//     await model.fit(xs, ys, {
//       epochs: 100,
//       shuffle: true,
//       verbose: 0,
//       validationSplit: 0.2,
//       callbacks: {
//         onEpochEnd: (epoch, logs) => {
//         //   console.log(`Epoch ${epoch} - Loss: ${logs.loss}`);
//         }
//       }
//     });

//     return model;
//   }

// const context = makeContext(comments);
// const { xs, ys } = createModel(comments, context);
// const model = await trainModel(xs, ys);

// async function predictModel(model, comment) {
//     const vectorizedCommentWords = vectorize(comment.comment, context.vocabulary);
//     const features = [
//         ...vectorizedCommentWords,
//         normalizeValue(comment.rating, context.minRating, context.maxRating),
//         hasOffensiveWord(comment.comment)
//     ];

//     const inputTensor = tf.tensor2d([features]);
//     const prediction = model.predict(inputTensor);
//     const predResult = await prediction.arraySync()[0][0];
//     return predResult;
// }

// const goodComment = {
//     comment: "este conteúdo foi maravilhoso!",
//     rating: 5,
//     is_offensive: false
// }

// const predResult = await predictModel(model, goodComment);

// console.log(`Probabilidade de ofensivo: ${(predResult * 100).toFixed(2)}%`)

// const evalResult = model.evaluate(xs, ys);
// evalResult[1].print(); // accuracy
