# Data

The NEU-CLS dataset is **not** included in this repository.

Download NEU-CLS (K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for
hot-rolled steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013) and place the six
class folders here:

```
data/
  Crazing/      Cr_1.bmp ... Cr_300.bmp
  Inclusion/    In_1.bmp ... In_300.bmp
  Patches/      Pa_1.bmp ... Pa_300.bmp
  Pitted/       PS_1.bmp ... PS_300.bmp
  Rolled/       RS_1.bmp ... RS_300.bmp
  Scratches/    Sc_1.bmp ... Sc_300.bmp
```

The numeric suffix of each file name is the acquisition index used by the contiguous split
(1-200 train, 201-250 validation, 251-300 test, per class). Image files in this folder are ignored by git.
