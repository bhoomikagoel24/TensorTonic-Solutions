class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}  # this dictonary will store word wrt their Ids {"word": id}
        self.id_to_word = {}  # Reverse: convert id to word in dictonary {id: "word"}
        self.vocab_size = 0   # It will count unique tokens

        # Giving Special Tokend to fixed Ids
        self.pad_token = "<PAD>" # PAdding                            0
        self.unk_token = "<UNK>" # Unknown Word                       1
        self.bos_token = "<BOS>" # Beginning of Sequence              2
        self.eos_token = "<EOS>" # End of Sequence                    3   so Ids will start from 4

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place. ((Assigning Ids wrt Words))
        """
        # Step 1: Giving fixed IDs to fixed Tokens
        # Step 2: Converting all sentences to lowercase
        # Step 3: Splitting the SEntence to Words
        # Step 4: Collecting the unique set words
        # Step 5: Sorting the words
        # Step 6: Assigning the Ids to other apart from already assigned Ids
        special_tokens = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token
        ]

        self.word_to_id = {token: idx for idx, token in enumerate(special_tokens)}
        
        words= set()
        for t in texts:
            words.update(t.lower().split())

        for word in sorted(words):
            self.word_to_id[word] = len(self.word_to_id)

        self.id_to_word = {
            idx: word for word, idx in self.word_to_id.items()
        }

        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text. (From Words to Ids)
        """
        # Text => lowercase => Split into words => Extracting Ids of words. IF UNK assigned it to 1 => in the form of LIST.
        words = text.lower().split()

        # return [
        #     self.word_to_id.get(word, self.word_to_id[self.unk_token])
        #     for word in words
        # ]
        result = []

        for word in words:
            idx = self.word_to_id.get(word, 1)
            result.append(idx)

        return result

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text. ((From IDs to words to get TEXT))
        """
        # Create a empty list
        # Searching ID in dictionary
        # Joining word wrt to space
        words = []

        for idx in ids:
            word = self.id_to_word.get(idx, self.unk_token)
            words.append(word)

        return " ".join(words)
        # return " ".join(
        #     self.id_to_word.get(idx, self.unk_token)
        #     for idx in ids
        # )