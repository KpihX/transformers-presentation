---
kind: build
status: final
steps: s06_1, s06_2, s06_3, s06_4
caption: Pretraining wins from Epoch 1 (75.9% vs 61.5%) and peaks at 79.8% vs 74.9%; attention maps show routing, not causal proof.
---

# 5. Transfer Learning Payoff and Honest Limits

> fine-tuning on 1,600 book reviews and interpreting attention safely

## Notes

Click 1: On "Not a bad book", I swap the 50,001-word head for a two-class head read at the last token, "book", which has aggregated "Not" and "bad".

Click 2: Fine-tuned on 1,600 book reviews over six epochs, the pretrained model hits 75.9 percent on Epoch 1 versus 61.5 from scratch, and peaks at 79.8 versus 74.9 percent. Pretraining encodes syntax early and regularizes small data.

Click 3: Attention maps focus on sentiment words, yet they show routing, not causal proof: deep heads dump up to 84 percent weight on the start token as a no-op sink.

Click 4: Direct attention plus pretraining delivers fast, regularized transfer.
