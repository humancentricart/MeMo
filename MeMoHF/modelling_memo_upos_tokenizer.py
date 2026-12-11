
import spacy
import torch
from transformers import PreTrainedTokenizer
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
from transformers.tokenization_utils_base import BatchEncoding


class MeMoPosTokenizer(PreTrainedTokenizer):

    UPOS_TAGS = [
        "ADJ", "ADP", "ADV", "AUX", "CCONJ",
        "DET", "INTJ", "NOUN", "NUM", "PART",
        "PRON", "PROPN", "PUNCT", "SCONJ",
        "SYM", "VERB", "X"
    ]

    SPECIAL_TOKENS = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"
    ]

    def __init__(
        self,
        vocab=None,
        spacy_model="en_core_web_sm",
        padding_side='left', 
        truncation_side='left',
        #model_max_length: int = None,
        **kwargs
    ):
        if vocab is None:
            tokens = self.SPECIAL_TOKENS + self.UPOS_TAGS
            vocab = {token: idx for idx, token in enumerate(tokens)}

        self.vocab = vocab
        self.ids_to_tokens = {
            idx: token for token, idx in vocab.items()
        }

        self.nlp = spacy.load(spacy_model)

        special_tokens = {
            "pad_token": "[PAD]",
            "unk_token": "[UNK]",
            "cls_token": "[CLS]",
            "sep_token": "[SEP]",
            "mask_token": "[MASK]",
        }

        for key, value in special_tokens.items():
            kwargs.setdefault(key, value)

        super().__init__(**kwargs)
        
        self.model_max_length = kwargs['model_max_length']
        
        self.eos_token = self.pad_token
        self.eos_token_id = self.pad_token_id

        self.padding_side=padding_side 
        self.truncation_side=truncation_side

        

    @property
    def vocab_size(self):
        return len(self.vocab)

    def get_vocab(self):
        return self.vocab.copy()


    def _tokenize(self, text, **kwargs):
        doc = self.nlp(text)
        return [token.pos_ for token in doc]


    def __call__(
        self,
        text,
        padding="longest",
        truncation=False,
        max_length=None,
        return_tensors="pt",
        add_special_tokens=True,
        return_attention_mask=True,
        **kwargs
    ):
        # Normalize input
        single_input = isinstance(text, str)
        texts = [text] if single_input else text

        # POS tagging and conversion to IDs
        batch_input_ids = []

        for sentence in texts:
            doc = self.nlp(sentence)
            tags = [token.pos_ for token in doc]

            ids = [
                self._convert_token_to_id(tag)
                for tag in tags
            ]

            # Truncation
            if truncation and max_length is not None:
                if len(ids) > max_length:
                    if self.truncation_side == "left":
                        ids = ids[-max_length:]
                    else:
                        ids = ids[:max_length]

            batch_input_ids.append(ids)

        # Determine padding length
        if padding == "longest":
            target_length = max(
                len(ids) for ids in batch_input_ids
            )

        elif padding == "max_length":
            target_length = max_length

        else:
            target_length = None

        # Padding and attention masks
        batch_attention_mask = []

        if target_length is not None:
            for i, ids in enumerate(batch_input_ids):

                pad_length = max(0, target_length - len(ids))

                pad_ids = [self.pad_token_id] * pad_length
                pad_mask = [0] * pad_length

                attention_mask = [1] * len(ids)

                if self.padding_side == "left":
                    batch_input_ids[i] = pad_ids + ids
                    batch_attention_mask.append(
                        pad_mask + attention_mask
                    )
                else:
                    batch_input_ids[i] = ids + pad_ids
                    batch_attention_mask.append(
                        attention_mask + pad_mask
                    )

        else:
            batch_attention_mask = [
                [1] * len(ids) for ids in batch_input_ids
            ]

        # Tensor conversion
        if return_tensors == "pt":
            batch_input_ids = torch.tensor(
                batch_input_ids, dtype=torch.long
            )

            batch_attention_mask = torch.tensor(
                batch_attention_mask, dtype=torch.long
            )

        batch_token_type_ids = []
        for ids in batch_input_ids:
            batch_token_type_ids.append([0] * len(ids))

        result = {
            "input_ids": batch_input_ids,
            "token_type_ids": batch_token_type_ids
        }

        if return_attention_mask:
            result["attention_mask"] = batch_attention_mask

        return BatchEncoding(result)

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, self.vocab["[UNK]"])

    def _convert_id_to_token(self, index):
        return self.ids_to_tokens.get(index, "[UNK]")

    def convert_tokens_to_string(self, tokens):
        return " ".join(tokens)


    def save_vocabulary(self, save_directory, filename_prefix=None):
        import os
        import json

        os.makedirs(save_directory, exist_ok=True)

        filename = (
            (filename_prefix + "-") if filename_prefix else ""
        ) + "vocab.json"

        path = os.path.join(save_directory, filename)

        with open(path, "w") as f:
            json.dump(self.vocab, f, indent=2)

        return (path,)


    def get_memo_input(self, input_ids):
        input_ids = input_ids['input_ids']
        memo_input = {'input_ids': input_ids[..., :-1], 'labels': input_ids[..., 1:]}
        return memo_input


    def get_text_batch_encoding(self, text: Union[str, List[str], List[List[str]]] = None, 
                padding='max_length', truncation=None):

        # preserves the original input_ids, without truncation, and splits them into chunks of size self.model_max_length
        if truncation is None or truncation == 'do_not_truncate' or truncation == False:
            raise NotImplementedError("Modality without truncation not implemented yet for custom tokenizer")

        # otherwise, truncate the input to self.model_max_length + 1, and return the memo_input of length self.model_max_length
        else:
            batch_input_ids = self.__call__(text, padding='max_length', truncation=True, max_length=self.model_max_length+1)
            memo_input = self.get_memo_input(batch_input_ids)
            #print(f"Truncation enabled input = {batch_input_ids['input_ids'].shape} vs {self.model_max_length} vs memo_input = {memo_input['input_ids'].shape}")
        
        return memo_input
    

    def get_text_batch_encoding_for_loss(self, text: Union[str, List[str], List[List[str]]] = None, 
                padding='max_length', truncation=None, max_length=None):
        
        if max_length is None: max_length = self.model_max_length
        # preserves the original input_ids, without truncation, and splits them into chunks of size self.model_max_length
        if truncation is None or truncation == 'do_not_truncate' or truncation == False:
            raise NotImplementedError("Modality without truncation not implemented yet for custom tokenizer")
        else:
            batch_input_ids = self.__call__(text, padding='max_length', truncation=True, max_length=self.model_max_length+1)
            memo_input = self.get_memo_input(batch_input_ids)

        ##### ESR 2029-09-08 # removed to pair it with forward_with_loss_simple
        #batch_input_ids = self.pad(batch_input_ids, pad_to_multiple_of=max_length+longest_length)
        
        batch_encoding = memo_input

        # prepare inputs for computing the loss of the full-lenght sentence, which consists into the following steps:
        # 1. extend inputs' length of [max_length] padding tokens, to obtain a [max_length]+max_batch_length tensor
        # 2. extend labels' length to match the length of the inputs', with -100 as IDs for the padding tokens we added
        input_ids, labels = batch_encoding['input_ids'], batch_encoding['labels']
        pad_masking = (labels == self.pad_token_id).type(torch.int) #torch.ones(labels == tokenizer.pad_token_id, dtype=torch.long, device=self.memo.device)
        pad_masking[:, -1] = 0 # ensuring that EOS is not considered as padding, even if pad_tok_id == eos_tok_id
        inverse_pad_masking = (pad_masking == 0).type(torch.int) #torch.ones(pad_masking == 0, dtype=torch.long, device=self.memo.device)
        labels = pad_masking * -100 + inverse_pad_masking * labels
#        labels = pad_masking * 0 + inverse_pad_masking * labels #############TEMPPPPPP

        return dict(
            input_ids=input_ids,
            labels=labels
        )