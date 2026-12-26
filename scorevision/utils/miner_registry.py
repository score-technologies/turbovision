from __future__ import annotations
import asyncio
import os, json, time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from logging import getLogger
from urllib.parse import urljoin, urlparse

import aiohttp
from huggingface_hub import HfApi
from bittensor import AsyncSubtensor

from scorevision.utils.bittensor_helpers import (
    get_subtensor,
    reset_subtensor,
    get_validator_indexes_from_chain,
)
from scorevision.utils.bittensor_commitments import (
    get_all_revealed_commitments,
    get_revealed_commitments_by_hotkey,
)
from scorevision.utils.commit_recovery import (
    is_recovery_commit,
    is_timely_recovered_commitment,
    recover_commitments_from_shards,
)
from scorevision.utils.compliance_failures import (
    ComplianceFailureTuple,
    fetch_compliance_failure_tuples,
    is_compliance_tuple_failed,
)
from scorevision.utils.inactive_miners import (
    InactiveMinerTuple,
    fetch_inactive_miner_tuples,
    is_inactive_miner_tuple,
)
from scorevision.utils.settings import get_settings

logger = getLogger(__name__)

HARDCODED_BLACKLIST_HOTKEYS: set[str] = {
    "5DvY7cxtAvUeA2Goq26LNyzqSfPyjfY9SUsD4bgJa5PMnVNa",
    "5CMaFwgm2rPka66iUcgAa2SpBPskk6KqAGWZeKVx8APLnqTZ",
    "5CfGbGvZz6YUUPT84ntoGHANy1ddk9xGJiaQZVEb9Qi57Foc",
    "5CG3NLAVRzs1uxqFHTjUaSESW4N7PLFYrRosjuh7JRKFoYmi",
    "5CqKodaU2F5atWnLBivA2TeQWoJ9jxfPwADQ2HAWfAQHNsZV",
    "5CmCgAKAW1B3YmBDeVJxxd2MbhMeC6n1esJsVFdb2qUvD55r",
    "5Fnx48i6A6KtN9a8pAxQDZDQo3Z49JeviaLkcJUbLB9yCM4Q",
    "5HBK3g2PURYZ99ufLRCfoqEga6ScT8KzVerxk54BELF7hZvu",
    "5FZiTikQum61QyzWaaGmsiKmH1eX2jLcZ61V2E2WBg1QAAYV",
    "5C81gi3bXLbAWccH6VFY5T7BNhv9usEMdtwxHUVqeFPJ3zy9",
    "5Gj9pWjksQXkuaoVxHRaKN1pmgQYiUddrNweY3SFBWMGo2QD",
    "5FkPaJTKgBr3rXX1YUt952ejVnwui4RZHoafBoR6txGkrSc3",
    "5GYVPC5tTnHEtqZ4qVCHfyRFmQ1SDHHo9nwECphftrN8wbRG",
    "5FkF684znSsYy1bjsaTDYpZDYN983Z5kavsvv6bNYyuNZQHy",
    "5GNvBDx7qBcUUM3EwLTD2a5qVyFcjKs7Nf2zk2qxL1xPsXCw",
    "5DvuNyrQQuDmzBMUDVNsRJSXBMxuBKAuKiJQUiTMAgTJoDoF",
    "5HeKKwL1jyZnKUxSxLjVGxkioHCV2bCci6eEN1Qdd81APg4a",
    "5GE4vXbuK7Q53AgSmwdPGrRrzUmjM4415K9JsbugS2JmcMgG",
    "5F1mgNNNzFBjmGnq1i5SP6svoSxq2n9wp4WhA2DG9ttUKwD8",
    "5DjwjwAhLGnuLYXFMtP5VuCeLiczEQmctiW1FMgBDkHKzhCf",
    "5HddqPvyeF1E5FYZTiyaKQA85mprWfoP6d3GriXvks8vJXUG",
    "5CVBjijH1eey2KobTcQJNBSBAFX5PtvdnqXKLZWswddvphMs",
    "5CcLYznNrKLATjs3aV8USd58wCtD6keQYqmRTrtChBGU8T8C",
    "5DUY4UEpn8EGewfezEKwFo4SfRn11mv6f1N2U8nw1LuMkA9q",
    "5GiwVmxPXh35sWtGJTjE8YKpRy1dc9MvM1VPrgtPMpmmEoxz",
    "5EjVevWZ8RD7ks8BX4YXXpJxSCasbSYitKHrQ1CqhQGp6JZu",
    "5Ec6P4FZZqDHGfrD2iqa3kFAR83rqsPJRHSJtkmrcdwjBYkZ",
    "5DhGGmDn7RrEjexDjSsRT5qWUMurt74esHqWKNyk8sYsaHQb",
    "5CPKYUx11qM4CLJPu6UDMutEvB7VT4QA1BxhoEh5t27DvEBQ",
    "5C4w41JTTSC3W7UPWmeppKDGTJNqAu2k7Nx7z12AZEGBXBrq",
    "5CArLgrxQ4GLPuMzb9Y7gYCfvuGotL69b7iTvXVKdv649kM9",
    "5CG2b2zJdd2sivzb3AEfDyVoEK4aJBtSbuw94ZaLRkMaoY9b",
    "5CJQPab55wqeCttjiDkwg16b5GR7voxADPu3VHPhVNWV8xEe",
    "5CJUrDvci5uSJTrN18T7r2YTavkV3FrzmsGsvnaUsrWRJcsT",
    "5CJs8X2cHSRXSdUKYrCrCcevK5LkmNfiEb55XEgkZNcnFtAD",
    "5CSZqok1zmt2VBpAqgsFrByLoysbzViF4JJir4jSiHaB3qbz",
    "5CUyvfyBFJoKJwvAMhnYWet8LvNdcG6K1VsgVrMQevRKfHUw",
    "5CZhET3dLGyLohLTQsjpMNSVssQ1g88xBoDAEMc9LMukpRDH",
    "5CiVzdvZCyj2PEit6e7RSnhMVXY5xu3tWX5hNQhgRUbQ1A3L",
    "5CkzEqsuUVVNW9KaruNgDSwohu2Z3j1HGmoDARGqCJCN5bDS",
    "5CoXyequMzZrEkkA6MwfMTuxVNXWUr14NGujoa3cdg3EdRub",
    "5CqkPf821oWrUNTiEjhhWLxnUBXiRf9Jr35bmrWDfB6nqSo3",
    "5D7nuaXR8Lrctp11GYYMEqckXEKLXLhqxuaEh7vzi6XJGn4D",
    "5DcbFpyCwLyXm3Xfu5izpp96DxtJefMjQRV5AyRYtDeLffv6",
    "5DeuvQnD3fFiFpXqEYLc3PgbvLBQKtnqRURpvik8usVS6yup",
    "5Dh9t36JU9oHSDyJ44XQP7xsDXGeChVZwLHqXUZdtTNagy8B",
    "5Do6BUVP3WjXe1PKESKXaCQa6afbt1At8gpgJ2THZVZeYxCX",
    "5DoHgTu9SzA6UzXMHnikoiYfXqGBBzTZofwvKgs34GPW5Q5q",
    "5E1jXkTmZw3nXfPEJYFuR9yLfkAeB6iLN7Jpy7pTpoWqkeVG",
    "5E1mJeKatTvGwACF8fy4VaxcjzCSFw3HxSyXYCYaWE7cSDFs",
    "5E51HuZ8a4eU2VYQfZdeMJWDULo55uxfm9UQ87JxTMsUXk1b",
    "5E7ND4HnnMYcYHJCfBgrvtQ1P9HaKMGekAWpXvozgK9o4vQX",
    "5E7vhYAhLgK1HiEJJF161eQHZDxUyu41Rs4uV2vXD678Xj9A",
    "5EADUbTATkEAR5fUcgjXadU9ogmfMMgneTbMNtqgde6i8qDB",
    "5EFAp9FRCYf3yweHT2XURVxP4A12nkhmoQpAXmSYz7dw5XhH",
    "5EKumErdDteNgd8d1tmTYLvAFD7thmXSzLvZTcnR58L1JDqE",
    "5EM1F7mEnqXNpd29NWaGKjcJcBNXrw2V21zW5wHNiZTUGkUJ",
    "5ENxR9bSU6SUtrzoaYJTw2TuBYuae4J2g4FLGE5mrn3SHbti",
    "5EPidbuDHyHZ8VYp78toNrsfUDjnz6W5s6XPgNK42Uh9Y9ta",
    "5EgrCbU1QDDsJndnXW6h3AdxfQX1TZ32j5ZruA5UN2vr4FbR",
    "5EpucAdQFp69BsUYfBfVtEuwiqTU7XawirpqUDZkKjMYAdUU",
    "5Eq9YMcRPjkM3WXXY5ndGKcsfsFfhdgN1cmKDRtRiw2EU9XN",
    "5EyABxgVHqJfuHPJgtdVCfR59ar9VBcmkKihw9aCKkim84w5",
    "5F445iMiCMXUjdKRP1VtEPN59n1fAScYmFgULLquHYXq2z3Q",
    "5F6rXye5FgReC1HpLGmEVcrDHxVLnKPahce93884zday93nw",
    "5FEeLFMj2J6NpPxNoTC7JauPgF62WwM1ZKGxKk3Ku5NWw1oE",
    "5FLoBSkmzy7Ab8m1RXUk3XnZBVGNm513XaX89TthD9yMHKmg",
    "5FWASJ39z6x77RAHeDNWBd8cdY9zBmAVeXrkVDUxadhkb3Hy",
    "5FWXv1FruZZMyvBNN5QS76aLeJyHbuVaAYGhf8QCZbiotSo4",
    "5Fe2qtT9rfXobCTMQdQHQRRtXiHf3eurDXcHgzW1SgZNKCGe",
    "5FeNceWkA6i3NZcPMiosoMm8Xg8JQV2kd8C6qqWsTo4EVX4x",
    "5FxgJ7PgLKpSm5sKDZv9GCw98txhcJF6FXoBuz83KP62xQVZ",
    "5G1e9VQ6LejttBRQrZbdiwMw7WamXoSLAMLVnYmS3KvGPrS9",
    "5G4GaDSzeUTjNmWVgUozJZemz6LwhJZgMro857ZZbG3H1Kc8",
    "5GHaqTTSkxswM2qierqWktdsQWU6neYVn1es2ikPSXLtCaqt",
    "5GNxJ6m12jE6B5EiLYn69Gm9bSniKSJcDHasFMccjpBPPY93",
    "5GTf2GH5fBUacCbhMDXEYcqcYhcKcpxwTY71zVAXVFoty9ta",
    "5GUFy8ExgLdxc19iujsZ77AMD4EnBc6SKEQxqdpHgG1Vyp9h",
    "5GW4y7frkK1xWtEVVHbfSVqX7Kn7BFLkAyE8v3Yrx4t9gWyP",
    "5GbZHx8x1MXfUfYkqFpHESxWvA7ntER8XzxprDW7ZU2Nfmse",
    "5GcE2NMgHc48gGpR4UQiqDyXuNKLaVeMBrVrfuZovwu8JbLQ",
    "5GgyWAHE75Jihopn5CoVJN2Atx8ziE4azHjNg7Pg2vukZPXj",
    "5GhKqFVfu5WtSWGNQM9vShBHQaGGVLsMSo1FUhJgVDCwJNWJ",
    "5GhUm2HABYgSC3PUyBuKexQ47cT3RBnSsgq7ZVPfRV5H6qNy",
    "5GjbnhyzsVqqEoTyrGDeeFMDYMQKmEFi4SiMx4BjpBvUdiJp",
    "5GnMCUJEgu7gjkSGeXh1SjAnfT3hQ8TyC41jDa4KXAij9L7v",
    "5GvTPBc4STfxQXKEfzHZ9Red5rQeGHPe4uRK7HwsYeoseTRJ",
    "5Gxhdw5P7pLsBh3ENS4Dhbq9GT7PjxCDBUfZoqgrf7wPxRfH",
    "5H1m3gqCizC9CQs9YJm7SzQn6annTPFpcVt2BHHUohS7muJe",
    "5HEq9QZi76QLBWEsoeLaWcR68SBHqRenDMX7drhxCMGqmkqd",
    "5HGkB6iXTzBRXhmu26dTbjbTvuw2yHQoKSn15xk5PLMYj2kg",
    "5HGnVLcmPKxAgVq86GRDyKXV4GJnENdiS1auELW8XnP54FcG",
    "5HNLwiZCrqMBT5pTfUz1DtSzVYWeKkQgGuuQzBVLtf27g2wW",
    "5HR5Rc32M7aN3bLRbwetwYkL1R8CXfS7vneHxAbBtC98cEwF",
    "5Hb3gdQBngfuyXj628VECqri2X8XZSdErSFae2bjUB3JYm14",
    "5Hm9t1qUqQY968Avw4K8W9KgZbrJptBNpybEdhvVw9pKE3Bz",
    "5C5GPfX1KjgR1YDPBCADcnR28UQy25CJw1tkcQVVvJ7ZPSzr",
    "5CSkm9JvkqQnTCzUNsEmqWJUiikG5eb9WkztUjcv7LG2rwoh",
    "5CY5auTcUPvymijZxHReVqNKmHs5qFt3X5MwVy1fweywV4Ay",
    "5CfFWzKM1AT47SVjRxLa7ksqdjkdCg3bsoBo221zk2WFmBiT",
    "5CqhdKhL1gDdxYBt3VUCDRJydNKucuuxZ1EHhEBfHo7GQKYh",
    "5Ct54MJJegsTgK1HbqUpZoAjvpDcoguofvtWUVAkKQeZCdL1",
    "5CtqLnDkVwVXYKh57Mmak9JqYcdnFaD23FkkFLnAT7hv6Uzb",
    "5D78MNmvXAgangdayZu3DJtRgJgdN7waddsqWZYf1byzab8R",
    "5DEykXVkAj8s5ZuX5iiBJa6X1ouQ87dAJRSd6zxcsEDz4BrA",
    "5DkJ8h2ns7EuU9KWMy93VT4JvpraeChQ1GPHWrEvYVfVFoZH",
    "5DyGLMtKtroriNA1a6WYKxrhrvKUMY3SbiGBNUtpFQ6U5RER",
    "5E1Waen8TXTK9a57xmijZD1utoTFMLfPNnbfFkvhEYX29QoX",
    "5Ec6UgVEBeMiZikciL7VogZXKBY2NJCMNZ1qY2wrLBnvvwFh",
    "5Ecqhez1dVWUW2i17Wtjdf4X3Bp71etwFXQHPrekCb7D5kpq",
    "5EpvXL4pMGBtQvZYhiYqqDzJzpQDoQazaQ85vEQFLaYL33FQ",
    "5F4kovuFSj68khx3UvGqHBu4wdH67Ua7MeeCasTeMcrNd55K",
    "5FCxLn1oe8rpyovaDMJaDAFnegZ9xf7GHATwfBZiuSZGm8RW",
    "5G1X1vih425XthcEPWY4HivRrWjvfm3nV4RByL1NGwCeuNxD",
    "5GZNy3CmgA5aCuZi361vvJBo2UskDtC8KxWr4WvgReq1DL47",
    "5Gbmes6C8SzSEnN1wuWkwdc7FVFcuaYsyhmH9F1KTXsqnzmr",
    "5GjUo4VKrjoB8AniH6Yb8gTYrLEiVCK4AfRaKVm8MLL5bdtC",
    "5Gmrj9E1xpCRr4LyKBEfRu8Av4z6tYoVnrSMUYrtfD6ZZRgv",
    "5HSsgBxtCZnXxh4gAbbW1dnZHppaJQz5aLMMnhjKardYfEKC",
    "5HmMQq7C1mbF4RBZnyR8ApkYxPzv9N3DmCMMnLhWurnrgfg8",
    "5CDJjBaLyBMfhu8K6Lhnw2kDQefHZCoY6PhLnJ6xyQqVgeh2",
    "5CJtSnidUptQDXL2YnZezjHLTLBXcYSNf1frtrqL6Lab1L2e",
    "5CPTnkL6tZDHFE9Yosb5NtdGKT9dQFjXKakJDSYwwWPmRVFu",
    "5CPa4afgmJwCiowpxZwRnXYCuxd5hzkiiFPvKen9QhhrfkEu",
    "5CnkLoW9GPnW7U4qUCoMs8KTnwxksCowRkYaXpijDKsGUhWp",
    "5CnyfWAXkTYUgQN2WV7x25fN6vqwkBcz69Bo1aiccx4wgmGp",
    "5CtWAYeVUhCL5yJa3wmizn36rvH3G3N9PJ1os7KLN8tZYUn9",
    "5CvjsiEcBkucViPGBqM5ujKaFVbKJHvxZjMzbiL6dhVD8D8X",
    "5CwZxPHK4BJF1DiGKGgXAPr7YaT2E7jxRsKtUC1tRheLqxPe",
    "5D1qRKjohLZmXnZBrsQJPRTcRqbwzqWjo9vCBjjYgCt76jQS",
    "5D2fsKigUvEToasQY2h6t23LBJwHZg876kZidyLNfnMKhyAQ",
    "5DAsjdwMt7KNT3AbpbabJws9pP28qCcBsekGZzfTLJ8kr6YW",
    "5DAvPvdUwWxhqEzL3atcDZvTn3K4RhodzFHuMYMU2tb3LvFD",
    "5DCgNKcPWsyuTXkgif2t7pUARL6nnUCHWyzTeinW4DkLz7hZ",
    "5DG7C2nNV866fDeCkHdPMsen7cgAwhip5u2Ht9KvdCdNnLqT",
    "5DHod62xkjjjXEhU1YFi6uhLdvNRfUdAuxvzck9C9WVbzFs7",
    "5DJoNcgaHNwuaapiPKpxgtuM4MdtJZBt8RTrwKC8kgjvPTfE",
    "5DPdZSFd7pphhXhkmTPJ3eFgegyAvWjtNQjM1EL9XHwf57or",
    "5DU8ufAXNMts5uJWQuDpfeEFLbbKr6BttY6RLFGQTqwQwAdn",
    "5DkgKnzjTHT6TRbkUtf7ouKAWV3mxwGzE1UjTAYQ5994gqp7",
    "5DnQj2t44B5kdMFHyC3XHYbUH9a2EymKaHTfPnvmqg1nvWHx",
    "5DobDsWYJcRcqJ1iqtNPeWWpJRrW4h61mAfA7FrEcM7Mu39W",
    "5DqpUqfckRhTuBBWcRDXfVUwanvH9jUYqum6CBLCt3554HqN",
    "5DsuyLrrQhXAN1xG37SeYm2HamusVbpjJkHYjnFXTz3NDvvc",
    "5Dtp9EFNfDVGKkGeK2ofFXgU9Ld45qFvgpQ61AA7Q77YtMYr",
    "5Dyb5SHoMu8R7XJDzZSti9QKFZUGX6qjrMSsEoJXGUM2FhqR",
    "5EA6oNocN3BrqR18ziUkegphZwVACfoJiTfX1iDJtfxbtZDq",
    "5EC6tBc1HMhBYFq6HmU4GVZU2m9waqTZMqy3UEGJ59kLFZ8T",
    "5ECb5SDts7izbE7m2YqZs7xpS6kji2YnHebKsofbikzwdPWi",
    "5ELZCEC1eEyyxRa9t8eQsQNUWEYVXMrkoAxUh2La7Cs3vX54",
    "5ERdvHYaFmd3NkEisUueBWUQZXaGgzND9ZUBp4YHpzitdvK5",
    "5ESJ2B1VPQZnfbBMBr3AdTPuqREynLBHqJLz6L4BjKSL4zmd",
    "5EWdVnKhB8WtDo3ZLpg4xbzgDtvwNCqpTXDf2idY1UB1Tdar",
    "5EcimrPEhNeaTLJMa8RTKwHj1pKFX3WikMcUtSPiui724SeW",
    "5EhE6A4pEoa8tvMKYpoQFGA3XyHS56UNjRPkJsDD9F7VKCcQ",
    "5EhsMGBW2wAF8crZCTqiEiKsoRwT1gtSbFC6M9hkUrVs844s",
    "5Ei2gooyKq2ao7h6VFAcyTC2kiRZH4wFZXeTAUka33svwcPQ",
    "5Ei5TUr7Wt5H5C3PrHHAwvtCU5LSbw4qAcihYcDmXR84xGpD",
    "5F6rdDGrjC8coWZovn7ZPeV6BE5zAJHm91SpSpuumq7yVNVs",
    "5F9ZtmdVfiR69eCi2PjVPwbLLbN3wubhvyC6TzijCbkuKdth",
    "5FZ6TWFoqGeTgHyDwSHADUnjHagFFz4dKgdSqVHdETDCT9zG",
    "5FbgmNqYt4kz61XBkc54qQW4aDaKt8R2WqG7AdcNHA4noQtX",
    "5FemNRLiMNNQgWZKQvQkKDwUEPqQs5HWYLhSsmrfpY524ggM",
    "5FnsjDaWw3zrXf3AENesMF2DUtCzNBwW125cqtzYjzT3Uhsd",
    "5Fqe2m82x4a2U3C7QuhdMtganKg4gc9TxJQSQRXKFxC2dwbe",
    "5FsPsftmEpZfp8khXBkbtD996SZCf2nQhchKqxAUC1TGLaqM",
    "5G4bixkQdDquAg67EY5ZbGf8Rt61phxxUHPp8tuRvme4u6j4",
    "5G8zekb9jbYqwsm5dDBoiZRL9T47DkijjDgaEXwjUG3sHqJa",
    "5GHhGFx2LEwyAnjWC1YJPVCJR5KcezAFZiYZ68FKMVnPWafS",
    "5GTXqaAo1dQ1Wc3PX3SCLSHJ1efGL97UYvzcyD94nRq2iwjJ",
    "5GYPmAaR2CEC2N4ewWgc7vt8yinNg261ZeXpCM7uevGzJo2A",
    "5GZVBKdNh9D64rCdZuxqU8XiEGYB67STPHZHK6xgHKN4CcJV",
    "5Gdo9k2uoSQLiBdFUi8H92NQKNKN4ZeQbYpqhD7QwepQdPmY",
    "5GeLo7dSBLWuFKZRJjVBv1aXSL93whBfN7wSH5cVPnQXkyVJ",
    "5Gp8RrS6dNFraDa7niD6uiixoPMmaRKqLmfjAm4xaCPiNwj8",
    "5Gq4Doyxqr1PaPwerNb9u77ao2i5eHRKefbyeLZmP2apBZvf",
    "5H5zvuSSgsQhPcju4Mp5vLT7BKt1NR19uGsQ2VCQmDGkf24B",
    "5HCBFJ7fAPzfApCaqVngfBh4iJCdmBZpmXTw4Z8mLrk7dzrt",
    "5HYtiA4xFcGVpY48sbHSxBUHVyYm3ZyWMoK4fhXe3Xh7s7kH",
    "5HapuYMj1uPfCqmWqrX45MDGQpdnBt7BjigQNmHaGtAYq2sA",
    "5HbHgLtqMGktKPLheHgy4TinpFtx3p24ynqjwimshaxHvAL1",
    "5Hj6oJQKvKe6cH8aB8V769HTG2hTaQ6QLyxnuVV8rY6bUMyf",
    "5HptSVpdxFPLpiMjcCFC514Jd274YismcfyfCFrAJwQKbNPb",
    "5DZQt68UFn3j4eqbXKKNNqhaCZ3vYEViNdExfAvzM8kM2CbM",
    "5EvwxftV4ijXfjbAKWTWyRjzaTd9XirPtg3rffvC4yM1smMH",
    "5FdwrXxQjbQoBkNFjgjCi6KHgMHm5FMVRDz6tnc1XAyj3Ljk",
    "5GZ2DF1rQry6DXEFSF1H63cDQyHScqXMLCzikxqsHhqKTr3w",
    "5H16k7U2xuXN2natejTz6iNPKpPEuS91kkAfcZQLqLxh2Pxh",
    "5CaPmzZTQw7eUVD53kMpR8AN4vvmj14uHApWgqPnVECPhFfe",
    "5GCVdL6Yvp6iYwuiemaLScwpvjeP5ipCG9NMiNCAbrSamLhq",
    "5CXKmmYYSj3JUG5GadcFDUXUGv6ocM9TQ8ztCqsvrb6Ltm9F",
    "5GRdJd6DqVoXEALcj4diGtpahKnv33mSDET2GRxP8BtXyJ7N",
    "5CPjh2gvderVyoS4dvxKLDYSH44hKDKobA57DZYkWRJMBCvS",
    "5DHbfyqnc8SyfaNtNJark3xHKiv4jVg37j7SL96cRdCrrC5P",
    "5DX7bHuyE8uzA4DkRuyhTViS8uMLu4SGbba3MRrg3ZPxnSDh",
    "5DXJo8CdMjCCkfv5PwCVAUz1UjwcFDGQqhtsVnHbtJqkLwbN",
    "5DcUkamiP9WW9zjYng8zpRg4XKnaxbTT6QksT86MjAiwYjGh",
    "5DkCPVeLP6MpXzFqPu4wemPQTKzcRQybB9r8NEyAdVoWG8Ci",
    "5Do2cYL26h95yzdhjw4USCt57Csy9S8GsKT4F4YedofaWh5w",
    "5Epky3i5ZxjBcYctvuefKZsuFuGbGtZSnAVk3GPjChBt8E3y",
    "5FEbiSr6otbPhhjFRqHDNsqvrKk8pxV8sLTbSSZrfeBzJKVm",
    "5FeZsuCUGm9UHiV8u1QkfqGx3SRGdPrgsjHcfNja9bSQYzu2",
    "5FkAegGN3LfvVzVAdNuvMUurJ7ZDHSTmiHuXr4Kyj2FE3g7H",
    "5GsXAGAP2VUxiASYsckMvvcWSb4zhm1Qzfo9PgELnnP487CT",
    "5H6cQgaDRYgJ1yrzK7mNyLfKTcrsNCCfHvABpYeFEqZoeH8J",
    "5C89wBPpe7A4H8D7ttgDoTxqy1LnAEtwX7NpYFTEZGgsDBV5",
    "5CCbZXva8VeQeJsrpjF3DWZPQcZaxxtpriAqAwWGjni5wvTn",
    "5CSeBYpYMriXUPL5zHNrprFparFdQsyKPk4S8dPxmiCZtv9f",
    "5CaTkYprZxCJQeR5aEKXJq5mrorC4BCkVLKzNAHQd52Y1NUg",
    "5CwW4gMAh2cqaBGqZPPdofWUXv5jJgZ31zME7V4dYYXXW1tj",
    "5Cwng2NPa4Qq7KwhxdQu8Wm5xHgUf86stXCSPH4w5svWL5Zn",
    "5DLuFCYQL3AL29sjJ9pNE4kxiwFxyzJoKT76NrTDoQrMs21v",
    "5DPJkqemBbDHfG9SnffvXF9ctWxXf9789zxRPY2A3YrDz8NM",
    "5DSLxgAUtdNLHgozDfBwhm3bWrtv62ELAGm1es18rtneTxXA",
    "5Dc8XdkrWFZ1cTwmm1b6DBhahP1CRug6BUPz3v87gDAYkTKF",
    "5DccnXYgbof5MwS7oWLCN1GhxVgptLrrBb3CvWr4drAe1Myv",
    "5DfJ1BmGSpcpfMn5Bv7ABPHpuiYsgsHFMAgW4RnRyjUuEbNv",
    "5DnknfBKNHMkYw2wXcZqZuNXbCEU1RadsFavECuibUmgAxqV",
    "5Dw4nn3fQSCNnf1KYgkRdZP1A6GdiXQt1yyP1b2zYBWuKeh3",
    "5EHT9jqaGvB4d5gDQdd1BogzRkLPuXXhPtaY8V4PNZVhUHke",
    "5ENcJMfftBLfz1um1CAS1vZyzQ1vCbEkBNG4iJZgoHPhRC1G",
    "5ENqHm4t9zhr3gfua7GNTapqQhhxjZBRuJJ3hFPDi4P3v1YQ",
    "5EPNL9KHGnzT11qoKGgxdq627rfJZLgSjAPuYzqER5Wa5VMU",
    "5EPWycKeEngyYwMybcjBg4wQsVbNayTPjeRdDdTq1Htpnfr3",
    "5ERKznLmU8QWz1ZbfVhZzPPyUg5poqry9nqi5uvfoaUt3xK3",
    "5EX5hqaKj1fcJP6SHYQViMAZxfhjBtzzefcDRpzCJkcFG9dX",
    "5EhPvNabQjq3XSQhPzrMVZztHvnxrh92mMoUYaR1HPUMbnq4",
    "5EhnmZkqsBDgv9ZYDcWRQjVUkHYnycKoNEjsRynFccGDxhoG",
    "5EsMYc8sK32DQa96bucJ9SpP6JXPdJMoaDfsQVs1BqN4uTta",
    "5F23jcTMNrqDpcfho875xyAaftqodTU3TBDB5xEvSzH9Fwhx",
    "5FBndiGA5EaXo4DHpLiVDs7vuLnG97B5wLPgKS67ZRjYJenD",
    "5FCef4ZESTW8rN26gLRtWx19vnftoSu5mwfcyMxhZvJGYo3w",
    "5FEb1tbnjAtM7NRn7ZGTZqYVpu2cb48jcEwnyxyadQ5hdK6h",
    "5FHWN3ptfgXZbHJYtontrvZx3u35tTdc6jSCthUbkszVTqGw",
    "5FW86bBmi5gRBFhfgLDAYWGY1xpCWBcHufQVypUGddu4SQs4",
    "5FpcQwN5eo5DRfQXnevMhhbNFT7iQwcqRcUNpbGnfDbVMqoq",
    "5FpuhJctjRkR3cWZbcqQMLPHDbKvqAMHSdiVZiYhCMxykD14",
    "5FvSDLnnd1KwFg4Jt4Ku6PCNPBheA3vNAgMF1b7LEdrFegWc",
    "5GL5q7V9iafpK6EPoKtZgnvYFaTgLC63jH1BmF4RP5bv25S1",
    "5GMsAMswffyKPbZwHAbXxkXWn6mSCKFCRXMwMNZyGgw8XzaM",
    "5GgxPhXTjqYCuSviqbQeYH5tEsFqUVmEawUabWcPZcfC67pz",
    "5GrjNzwJCQtY8swaRRnXUVmaaWokZybxUJmnhDGVUC4Qi68k",
    "5H6vHzfTfZDaffnKX1B8WRcYnBPLemzdQRMN68kCEpW4Vo4P",
    "5HBAYNbGxdxvH6sFswjApG2W1BpppUuoZiuUK9SQMeJTvhtg",
    "5HBq6tQGvT2dN7cqGh13iM3hHrbQBeLWcBkDtxuKNVhMzN5C",
    "5HDgWWiS2FkiKRMsdrHUZTNJxtHPsWjRwMjHYDAuwg53ajo2",
    "5HH4kCdineEBLJicUwreKMZgcn9PfBLQfno1XmxPekbCyHH8",
    "5HVY4BEW3TULhEPDhGsgW694bVTBEEFXvrR3KRfVv8uk3RTY",
    "5HWEL49pTH7q9jCs8eqp8acjykmeE1w1xBJvPj8XVnesVkCS",
    "5HZKThvsw6LzEhjud5i1VT3BEyjZWYxmqZUSfYbyqDJ23ZMA",
    "5Hn9eiK3TNPKZVcxNCew4mxtNF11xq7PRNprEae9g7hC4ddp",
    "5DPfXycuhrWtJSGKWvNak3bq1gCZbHvim8oEcYP91yxMYnZw",
    "5C4i5M3jdCzZCjDmMTjETgckgrkXNgcFZVxrehpUPEnHTwve",
    "5C4i2JtjATSiieAcphH6u9zeboqoL4Kd4Pi6XwTU8STeCcYu",
    "5CeAZYxgoaLyZ3nFUctoGLXck1YM4TCj1zE88C3G12YnFAGY",
    "5DeoLW3tD3sSDdF74VustXZoSdTvYS3hVzVzNDppuYYgd1FR",
    "5FKv1mhqFXwceR1GPwHLT86a7mKK1iET851mfvChbP1g2M8v",
    "5FXAenFTMpyWUSUzZ3MFf6Zb7TRMaeQJDdrjV8qR8uZ4Nve2",
    "5Co5KZf2s9nEJhtD76V3aFrvTAKnpmohxgRe5A2UJ54d8tve",
    "5HpTK6WfEn4A9WJKk3rcqM22itV91qw8qm27hUzHBJJAaxJx",
    "5Cz6YiAn9jffDZPa9WMWfu51rQqSyUzmVDtG9K1oHKQwZDyS",
    "5DSXNfw55Vvz3xvraDauVg89i95fwqtGTRcBRYMcTL3UVbAR",
    "5Ggbu8BXY1zx1WgFK3JV4aWyin1dGmbBuQhBQhkaogAqhVtH",
    "5GWCiyVzWZ7VnA7LxBsDRnxrtVDc65S5KKzTRzUs9WQVudze",
    "5GvYXgHPCHfuEMs3xj5oWdKyoGjrGKETkeK2TczobdMPQwoE",
    "5Gy2c3ikC4cofWh1VB6FUdogqiyEMcKKfcRhPo2CK94b9NGv",
    "5CPUBZaD5e74ScgXHaJkXjMgW3ZM9rkiJ8rgVK6n7eij8Y8F",
    "5Ggwm3ZNUoWmz8GLHCsRXcPrqXxDndaki8w895aXhGAPmt89",
    "5CyZH1SKbNqgWqmWjKEFctGWYd2t8Vv1qB9mmjoenRNnMMon",
    "5GCKd4Y8MRUyd3TYhxVkPRNNoWDhmPpdXyDnNsTPXuZe2ACt",
    "5E7YsWm8CF5UMtiP7dpnjoMpGAR1hTmKpAdyeod2zZgDu9Wi",
    "5GENbAYP2xuzdYVXRS8C9v8hdgCVfg4AzmHzenQeXmTZN7sr",
    "5HpqWi9V9twM36GXqbfH8dwnWfbrm8ocTXZJCjbiShYHwdFq",
    "5HBCuZTu4DGhX3nwA4heKzi3R17tgev1jaacmDAoU4wRxLD9",
    "5FkBtDYeJpMsBx5kAPdp4mpa6qGJeefdvZQMgd66y2mbLHSS",
    "5Cm5LKAWiZR7iDsSCXJ44z6eaK77MZTzyZ8YeduZ7guFdjMe",
    "5DvN5a96h2tkAFcBwQQCmmbztR1PJn8c58VZ6EFurhTVu84E",
    "5GssUt4voL1sJ4rQUob2NcGnBaYpyvw2z2h1DLSTAAeLkVrs",
    "5GW12q4yaMk3rHmyDULT57ppCrVbtmGcqQYSuwWHEyxp2p5R",
    "5C53wPxDsVeKr57VADzEaFQpbaMnHp4iNKCmqJhzi93yGtiZ",
    "5D2k489yN7CGgeGPQvcPuGrqEXBigvLx9JV5cJehB953ky11",
    "5EsZKESAziowLbjwu4brR3wRJdXacZTrCE8VtS5z6gGxEWXP",
    "5DqgrT1t7nXkEjrqWMkT48X5KANhNvXkvcj1siKBCLANmSpX",
    "5G3ZSJnCrGM8k9ebLZLxPxq2Vt4ZE9FGnAnCDojSGdk7m2bC",
    "5C5NFngV3hBsVVs6ndvft4b1E54WhC598MDHS3R8P6qhm3Eh",
    "5EPXU2Z7FZxAhXG1a5N5qJibd4XTW2zb6ewroAgGtTBXMpLF",
    "5HQoi28LWspnJvrHpAChZT7ZT3zbrYA3MzkD71RQYFnEFSkt",
    "5DtgC6ooPUhsF31neKSdLEuDHpoWTi8mGrJvEfZj7efdgd7g",
    "5CRuL642ojTTDdt3UsYyhMfQKzJh1dbu9p2C2ZLXDzeSWBQT",
    "5CJcNiUqyFLSkVxKA5EVAiycun5kbEKC2xbbBDrzHAk8RnZw",
    "5CzFaBb4btFh48yvFRFHZrXrcBs5QqXUKeVMRzdgLwwg1TrH",
    "5DFe29dguL5XMoRGfaceWFUq9J3T7uXTWA18pvgy1drWQzEF",
    "5FmjuTsBY44BeZ2vHWjhjuZzHrd6jTY3mgh98ackgkNFEvXg",
    "5CVaqERXXGvWxPcG2CwD4yx5G8ChruzTEkrWfgPT6tsot6Y8",
    "5GbWZewrmVzkDvAnAuEirQzAPemMTnqFjcq98frsZZvKwH7i",
    "5EJHD8TsswxVhwqaxfRVVTbcHTowuSg6Xpt9t6pU4ArBMVed",
    "5EvVUbCX7ere8LNfEfoABnugqWC1CvWczj2e2vaWT3Gbsshr",
    "5HB8S9C7eBLmkMATRcs2H4ndcuePKyVpT4tCsAUYSCThfF6T",
    "5Ci9mR7sCGydnUUXnQ78AcZwA4pZEa5hm9Ekz2YoAQ64Sy9B",
    "5Ge3R9mHqJqbY4BCsHmYeLQ9rjLMqjRxXPM8GGk1EaDpSxZ7",
    "5DcWUjRgiUcraQpw9GXM3JAXrgDZbLu6hkz9shQukhMEkmT7",
    "5CDDUyhFnYCc1zHyrtDUxFTUYuminbwywKagNmxfdDC7Kktr",
    "5FnF9mFDJVFQ7hCc73LnREwm8RQFxRfV472H55PtSiLoLYE5",
    "5E1fuSTUofPvgfAUVEF2WDDT6tw5gyKjfu6UfgfhxzdXP4nn",
    "5GgVkRTxuUKTbkfKBnYTuwCJDMs2LSUFcN1q28X3JLdZVDiw",
    "5CcnYQEEqYD51ymuqoXrDfCRo8v3wSfoLJW7dxaBHM5cqNUu",
    "5CewcrU9vPp8NG1qD9gF5HKRu76LQx7vz3QXa9dwsieTaYFm",
    "5C8MSPXgg2mDF1D1bAxYMvtaKpCgW5ozSueZ4Kj4xvyPsq84",
    "5FePDuSAGorfeG5cUZTNiTytBSrtcM9MV9yjYwfLzjvJF2vo",
    "5CUpssctcQ18ENfLR6f55uAqCGF8pNvzttfhd2qgF9tHERGb",
    "5CqgA6snBq2MJbnsvKjxVwG2SoZSH8UxWjtkJidaTjWaBPHs",
    "5CqgSxh9aPYvbW9NQZaTos35RHFnS4vVkeavmpzrsRpAXkm8",
    "5DhSX9iEPxAgrioV8ymSLWKc2rkVQKxtvnFV1tGp9NMkSNJH",
    "5EWUfFa5ExaxdBgFPNjcqbN8UVsmom4NtrYYA9uzhLLvCPAC",
    "5FcTfbBBoPte12o1xrfPwHf9jrvM9wZVyky87CJ25x6mSQeq",
    "5GHiou5D6MimQLKG87nBcvGV9RXmoFthx8idz8KT9Ub2H2cG",
    "5EHqmwSgtwHsFZGvnZZG2huxkBxZ1Z2EzJvgC2rP941CS6aZ",
    "5FhAxv2RT9q1SL2rJc1xM8WNa8Nnh5u7yNHaV7U6coqYHat8",
    "5GjEHDARpJQ4B37aGQQpzoTXEzwt4eYip8XYYJ6s9fDjPPuy",
    "5DPCXNXYpTC6cMXMfFDwN785tKySuTE91L3ePSSWq3qKsGf7",
    "5EWberLv2XGdi57tvEpbVH7Gu2XXJEEpzDKwXDybuzDS6ki3",
    "5Hj92k6WDCXYYAnWdaNcWqJUCoL7fFXAcenPHmUej2d6wL67",
    "5EgrGcikyF5m1Z7sU3Q9UA8SzhvvpYScK1QwssJv8iMh3hir",
    "5EkUvyA6sYME9wQTRwFbHvQeADy8ncLwaNMd63P8M4Wi1Hk2",
    "5H1jyFr1CMXyviYtg7dRgsFUAndNSY5Pa9yZxqaJ3TMH8Vuo",
    "5Ebn4kx87dBs6aVnigWfe2T26PsQHRAQ3rLCtmqUQQi7BwNh",
    "5FqQtoBUapQS7pnE94DtR35UjfPqF2yrAfELvRFkrJfeQtHi",
    "5G218zr5VDxgd5rYWgiR789BaTmZV8ZixAwTyzp3asQRXFd3",
    "5EygjDe4XwNd96pUEfhiMqn6Scd3bP7uohUKjovzmStKNNVT",
    "5Ge372KgW26xCdT7Q6MYGfJAeZVf1YuTb9mQkTWXDZoPqKGQ",
    "5HijQ72MtxEhGpS4397BoqdxwDW3RDaAJzwVqHstQRBQK6rJ",
    "5Cae8EHTSh6GBia3h5qKRmU8cbpQUgENUyKi9EHzFEzC3Abu",
    "5GgDkZWqBbAomUY3i1vCqk2Fm36LHP1PMq3wvS63GVL3XeHW",
    "5H47DKTeyD5rCugAyKiTQEv6Y8CrfMDncTtms4kq5KLpRezK",
    "5CqKdSP3ZYJKJqZcrijZnqMN2NqDDcw8pUWmkee1gtGxoFkD",
    "5DRdzc8ycF82ZMZUKWKgfr7Jd2i84M8EW4r6mposFavYkJ9X",
    "5HC6wD7CKrFrDjVKPDURPcsyYhdJzwrgrwuZpMc88jekK1yM",
    "5CDhk3XooyTJQtyLFbqMMpgDre4xmKxGpHoBM2y6S5Hcffmu",
    "5CaTzA89a5QStiFocW6qyjW3kUD73BdCbzerfTp2J68vebPd",
    "5E4RELMGfwYFNkTz9nVgWN7aJTFPepktH4sXWzRPVpMDRuiJ",
    "5H6U6MFphiKsdBD7Dktb1gAmqBv3zi3UHFBmYJ2DgM7dJeP9",
    "5Dkwp2boMaDVwU2ksDGCyMY7QigHxFbnoaERJEwdEGUR5Cmo",
    "5CPNAeKtsghuANthmt1rsc6xpUXCqpWtPot2d7TLoQE8NREk",
    "5DPBGB9572doX5WUoVX1456s8QPL92yAFusHLHxXHn5Qvh85",
    "5D7bnJMMzaJze5td19ZBonus1E4KAY7qTfWutbUJdn3HfSay",
    "5GbrS5HEchpSQT8yRJk4cxsqGE8ZiaBp45HsyUt9PDeYzE3e",
    "5E7VEvvNY2iWXJQrnehfku2mwtFKysLMcn3bv57oSVQuk3iB",
    "5GVr8DZJwYnot7woFQbtdhDcsnpu6rGVQFR7jBQGDBW2S9gM",
    "5EDAFXugKXQqcwe4pa6qJ3hNN3rrPN4KP3z3YKwLMTp1b8tC",
    "5Gxt6NtL6KJLy3eoij7bwe8TYvCcMMvivVgqmoAoLcDD3ZNJ",
    "5CeuQ3SnFP9rW4eLx28ewYVcMED8z4ESmchCENDiXYSQMM7h",
    "5FBzkQHjAtXqxnG8TXLCcp25t49JGN2SgpmyTuGd1u7Psefx",
    "5CV74erSLCXtCpLwXvUHVRgPt6U3ooaVPAAs1rZNshuvq4Ew",
    "5G7JU6F2ysWT4EJWdbcViRV238VEnwLRpEFZ6ZCsQ3PTv5Dz",
    "5HEXTP8B7gZxcZPrjmb8x9QB5dqPHqLU5xNsetxofSBq12Mt",
    "5D32soKHuUkTXfABH7LNjghs2on1fuEvxHcCDMgxGnrmYQxr",
    "5FLitzqojA5AgVwxkyRVxjTJNCbt7TNhL3ZVeFBjToJwZ94e",
    "5CnmBANztQGDKsqgYudrypop4AG5dzJBAuLm6rNJ9SghW2ip",
    "5CXgoSTGi1tLws8o3u6L8HkzVWVv3gPCjJx2hKXdgiXk9sNh",
    "5H1DKHmzeo9Z7n8vMeNN84VzVHCrwM3o5Vjh8CHBMoweAiqk",
    "5DUsFsNx3QsBhn5ruEcDkFD7p6JjVJC7PH3MZFW5TLGZ6oMP",
    "5GC4widQnDFw47bejKz1tCKsR4nVosPXT8ciqwqv2gnrmCvA",
    "5FqNDvuvFCGiqm5wafvXCshywe5FNvYkT8dZdtHDJasewCpe",
    "5CkWnuvNLAqpz14haxqAv7hPMsTq31ZRQqu27aEz83iapHkU",
    "5Hdj7p83btbFwNhcHz37J2PxeGPMGFVgeqviTM7NYzzv74eJ",
    "5CPvnMx6UPqnLfPWTVBvbzza1mbqQhMhYKx5jYhEp38amKZG",
    "5HdgojmCSeQ6yx1nKQ1y8WCQtucYvqmhWwpBnPhrkJT3QSxm",
    "5FjUSNvEhV6kNN8Q8fj2hFS3C16D7qgum848XFisUjPUWjFV",
    "5GGz3yzo2M6J2LKn4TcxZjvAebwX3eUwty5cBM5cxsUpzs3Z",
    "5GgobFwkVxCSoiupk3v4t6V2w6B9mNJ1GoTqmVH2WvVVw7rJ",
    "5GdmsZ3TRisezp7NR3Ht55iUrYPcruEvBdEigAZFiSS1ejVp",
    "5Eep2JUHBwwrUULjEeSvAtRXJBx9zZdx3q3Us9ZqoMGFWKda",
    "5FZasUziMnAHWUmCZbvyMbrQCSGTNjwDM72C9t5JfzKm6iLM",
    "5HTF4t6bGTtup8rWZ8Aw49V5aQcGrZDqU9z92UcAryJmdxmF",
    "5F1tWkXuEsCrEo3zdVs6is5TTZ8Re4PnWTbz9Fr3Ncr4fb1f",
    "5F9aCbMd3fjmyjTLmPHvUfg5oQxDp3yokRfdMF7qLrdYiown",
    "5EuybqxicgrvgGojoLsZard3Pfk7pbC7QMrNKGRNNpPyS1LN",
    "5G1pX7fFAaVNwwpw4q4rc14RGdT6jm3kpoiv5kogMhTvHU81",
    "5DqAjazeSxqFH46BZ1yiQfGk7yszcptnn28FzPFLwqWqHjTF",
    "5Ei4DkJeRcZSDuMXLPWPQHaKxhQrDJt6PPMSpMmQHpyfe4Ga",
    "5FLhfHLNb8KKEJQhZioy2jb9RrUnwHRicoyTN1mrHNmwCcox",
    "5HistoURSfKegPo5w2WxULU9C1YmBEJMipEMqbw5FA9NNhJp",
    "5CSg2YmXxaViZEiUhH1uz1iZwYACtLaM1F9DW2FgDMLWdk1o",
    "5DD6TyfQZxXEHEHKfgK53BFn7FL3VRU7ZP9uTvoJ46agrhmT",
    "5HE3cQV6Kf2Qv6DBPTTi7h7CzuKn2xn1FyqgoYWfjJhgbWXv",
    "5GzYm7EvaJeJvDjRpwYMbUU3dUMjWj58cr8usiyVuXa7P5nB",
    "5DZFrbom9mT72Gg5KLvHrZw6Z335PzMAGvDxZ3YPUsSDqAzY",
    "5GitX4gtNb8do1Ki539EBnwZVAgmFzKpYEENqAyTDr3xSXKN",
    "5D8H4gndaN938TVZmBeY3cSKcRzEPc15D9u5TeRZowktascS",
    "5CUStVzigiLc7pCYzuecEFsK79tRWFvc3EQtncYJUWvGTTrj",
    "5GTpCG74bD8dJ1SB8CRQGanKdweaiG6rDNuzfjNZ6ax7TfaR",
    "5EjStrjFUpcYzvMFc6MHoFafckJQuscs9uNLU3JMeXML1yAZ",
    "5DnfvZRu8wSNurBfotMEDi2vnrajsbSiZEEf2soGKHQWoEP3",
    "5HMYjF8foqtEnjtK1F5J8oChFwC8Z4m8bHmE1o6fmxEhvcyw",
    "5G9Z1xfBsARG3SqZwi1SXHVNwwv72fA2BHwFoVztm8nUnZW4",
    "5Ehx5wQhCaP3fnYtU2tmNbhJrMw92F2n8qHh48VV5pw2o933",
    "5GjT6qa61ZncQZT6a3dV8rEVU9A9jECaZMqc9NmZUZVKuShg",
    "5GZBauh1z3Y2SosZ5Zss1PaMNKpVfR8mj4rRpz1Q66iKrJmh",
    "5GxzZZvjP4pPUzLkdatd18btrwQfeMqezpEN5Re77Laqyogg",
    "5HRQGdueMm95E1qfzbJfQTuWMm2LZL8hMhoMVHV8PSA9Bu1N",
    "5HB6wRANTUJ5HaFpbJg26ckNpnbKC77EUtqMsadhqhxZUoDd",
    "5GuneTsAKixnPimSzxZHYUcyDBtZUzNKxsubiheJF7cBiqu9",
    "5DHx8m8XM8GELAva15EfmyRiS4rWeN7XXC6pFkS7LyTMbWak",
    "5GeeYEqcUiVKJii7iSbAwmBK6JQoTmtu9bp8wJuANJsuZ6xw",
    "5GGvdyJejNsvsVZ7Fd3r8HkDLeHiCNHkd17z5YbWWXJgtBzX",
    "5Fc8ve2A2yU9G7g24fUA8SUmfoW4uEz6orMMotFZmT1GNENy",
    "5E7MY9uF4n1TtwK5J5fzaDgkYUsrGRYuVa1QbjRNEKouD64Y",
    "5GayKsVk1ZV9A8zD7m4epPnMKgkHcxviKttZHwFVDqeVNhLw",
    "5CfS15wZDwPyECFtiXSB9DZQUpkm4uJjwb6mEGZXoBXBWJyq",
    "5HbHLG9dh9ns2hKFPQAwHzPUvVuPdXZ5kW6AqwT87y2vXWHE",
    "5FNriFBTmaMzUWjDy2pS2tdggoxHEuSctpe2PcMR7JrTv84p",
    "5Ew5ajrFy12tzcomK7HypRbASayutcqtsaLABPFSKKv4ngFY",
    "5E2bxaDxQrDighCwYmaSx5BK3muUVkVqkE2gA9Vuh5v323nV",
    "5CkELPMkJGr9fyGmGVvsjGtyJSb1stUNnGSmfdkcCCtQ3eNe",
    "5HTyN46jfQzCCs7uEDJcEBUDxSX7a8BqpoXfHhPXurBtjZkr",
    "5EezDLnBopejcoVpp3m4MGDFMELn579rmVd9f1M9oo1XJhiz",
    "5CVaJgofJGdJjS1axHJb7XaW9RXpenKYeFCvu7SXZ2Lz5m9F",
    "5GHXvhKSrVKm1v8G89cJcQMdASJMA773s1B92MBs2SV17Av3",
    "5CG7ujoFqBFqfYZGXntHPHX5ijYJjAt3cFzZhL6WGQrvkqqE",
    "5FLAkhCym71Ktie4wJWFJzRQVs7Usxzhjr7gUkSPgEFTgHP6",
    "5DPbBkLaHHM32pbk8kZibijdH1FHNHRBP5QmMo67766mRbam",
    "5CZdxGVFKoTqHyBBSWgBPCpkf9WgHQ41xaXYXCYxWt9Y1aEE",
    "5D2jTUiEYejg4opMr6WgRVD1RcQZaehtLjZ8GZHnLv5vsqLx",
    "5Exe5E2GW7zDij5pUp3YQUfsRAmBXu7moLajHX3NbZRyKGXr",
    "5F4oF2DS6kdT3bVJRWbEogvLoNdXzQN3Ecocy6TTG5K3otDr",
    "5EfToYvhvBXpEJyY3TnBg9zacrYrX8Nz57w63HLGzoFdkxFL",
    "5FeT5LbT5Yr1YCVuRrFecF1WA1g2n5X3usR2oAJNa3yxjUoe",
    "5CDehss7ZfXNkNCqwFk68Xgr1hGHqtL99ysayYBWE19hQBZ2",
    "5E6y43LXBLujrVYxu8xvGV4yDRTqiYrRpH5UHTbmfojiP1ys",
    "5DUAoc1iVGaMsJAK759Q5rxGpx3yesuw1RK9cDmshH3bSWLF",
    "5ELURtjpYcfRo7WthiZ6bRpgBdUzLFT27479KRAEHcLbZZAd",
    "5DCy27uWLVMXgvp3jrd71s73XY8LWPFLJWemeEzJqEKb2NS2",
    "5DS3BZQHawAEyZsMdvjrCm76MY4aA41fUAyCS1revnQdtop7",
    "5HWSV22YHcdFQk3E5KiRa44SpSy7EA7aWuEJ6VNNWQ8H2Jav",
    "5HEYo3YnqZAGieKZee25DHfEzMcWtDHivXLy4EyPL9uDCiSz",
    "5HikMznd7tCu8ZmfTRi9sdYiwhitM1uRwyVNc86ackgCSfvM",
    "5DPYuyxHvYDsH5aefcEJafgC5sGELqGwy94WtjbdygZnHXVb",
    "5HbdMZQNBWhvu1bXwN1epBQJm9k5vGUwuxkwPZHqDbeqsvrn",
    "5GLMsQCQdjqwmGa93Kqcg9BRfrvuGG9rTs8fx4x7Mxvz9jXC",
    "5FeBYwqv1pdQgmbU3rWdsq2ucQsRusLQPYTFobzeebsgAy77",
    "5GnBmqxN7TniMxB4f47oaj8q2n4hBmdDD98vmDmoM1h3zuX4",
    "5FbQ31gZjZCCvhUhmANW8d8X2bZsqTXTBHpfu3GLBn2kPoJL",
    "5EChmuVRLkEgLmi5rkGFcLU4ZABVzVBAXMWzJGkpFywWxsMB",
    "5FBnGGmVc5eesTMw8hLru4G9up3L2hkHgFUBtepkES6rpK9s",
    "5Furu9e4opsbAM1fy69u7z3ih238KaQYxcUcqdkRWKS2rdXU",
    "5EC3FHNMQeuvMafVvBpg8yDRDfaGJYrRKaNTENvsR4eyC1CW",
    "5DkkN6YqVkaygmJgW8T9KbUb32QtcNQNhwmvTjt3jcXqRNgS",
    "5HKBnfLpDQYEybM93NpRSFPExpyzwxHHFG5U9CZGoVM3oeFt",
    "5D7b1xcZCbt9t61aZun1fzdi7U1YWKtygzksKXTnKyX6irKK",
    "5Do85Hutg1vok1NHZKW8ZZaReCy2ffA5d523BnhXRoN3DgFA",
    "5ES8PtphNQsARBj4C7ZWxwbP41Mm1AYzMdrtakrVXoKmJK33",
    "5FmoS4a2uN4NjuWmyxKtVM63STeaJHB4JAuyZUSruQQ8Wq8n",
    "5F6uo8JPTuV8EzHdJx2qXjHKpiAQ63y9uhDn2YKJ9FEHH7b8",
    "5Hj7v1sGfCKLiLjAjzDtW5xBJ1Cv5JgBEjrLAEhjAWmjwysd",
    "5Hj7UPtCroVKnzQVXhawZQdMqkFfM1eck8U6XHQTSTNQ1FKa",
    "5D2dGcKYhcWqK25VqzyRjfZbU9cSSd8fE1TKHnT5N9PC9XYW",
    "5H13NoAixmhuZJCbPjqM3sgA8R8iG5gXf56g9RKQvgZzUzJa",
    "5GBwe728ibsgPxntPvSw77xJwSBBwX2gHQqSCCEUpCoH5TMd",
    "5EqCiT36FUUED6nGZDNkYRuERuGq8deRRVhD9xAzkoJgLqcp",
    "5H4KKTyD1XzxnisYHfw2c1oLRqiXyBkLTce6JJSor9RMmdeF",
    "5GHMmDLERATJEYofYuxdsoEgSVvQe55RN2rD9qfp1mkAcjpG",
    "5CZpRyUWkznLK5g1V6bSsh8bp9ZUrNRbnQQNKZr22W4MeUmS",
    "5EUbZHgcbaXCRGzWhniUNnZYn9usrStEDMvda4LPkUSS4k97",
    "5CaAe8aGWyNkpehXACGG2KbGsyAZBToixUdxXRHZc2wJjdRz",
    "5Fn2bzyvhMxiGgAeQuwSZRQBU9KFzmj6TbJSawefAV1ttABY",
    "5EcnPJqnhiqDEhzsj2DE2TKRnLMRLvniuYEuZpShJh4Eqin2",
    "5EqKjXmbqZGN53PxVPq2pDNzg51hf961Smf8QNTLstWZtLpr",
    "5H8sz828GKXCiEnkUpKPscuvtipYbizLHdLfvfneXMQTipzU",
    "5CMagPb92RML68Wfg6LEssvpEJcHKkFAMzyN5ABGgAh1mJWJ",
    "5DcuLLa4qQySVuQzewR6ZFrK9avVjNhToDDemVdNcq2LC1tY",
    "5DoLhNaLHbx3UbQY927mnX1XFe52Zn162zi1F8sGx19w5p6T",
    "5D9p7VBSUZfuh8Avbmw25Zzx5PgLYAV3emeaZQDwukKe1hmi",
    "5FHajFE6sL4pvzDF9eXNtj6hgqqtvo2RCs6uwXqU3GfT9jTA",
    "5CXLG3FexBG3fB8pMoebgSL9kuCoxeRJDpLG4d53hwGz2CbV",
    "5DCMq6Hy1LJETE9PRneNEvtwJQjiQZ8cBUWieCHisTQMTzXe",
    "5HmdoSmZnfAp1Xtd2RmeuAAhTUdQaHcQaFz9QDSkayXFrwTz",
    "5DDW7LAzvkEfeGAL2evK7XYVvnTGjq5vAAyS7Z2ayB29TK9K",
    "5H6fuFG4459GUZ1YRGczTLjc5G7hPUwAPf9L7MCkYrztKZrr",
    "5HomKRtAKonHfGourbczW4cXr5LrrqFR764mJqukdX4vTKoD",
    "5DRpTCMGeeVhR3FRhJxiSUZHofdPeUFXthUt6He6rBVfGoPh",
    "5GQa1AtvGqZmENdSLNoKGF1JbjN7s9LwDSiGuE1Cj6SzbAMP",
    "5F23kHmcb4T66aEMKQ4jUK6qfq2ry3oGmyiFiRWzrhypspfE",
    "5Fbf6NFvwod9jkDamdWn1buz3nHhATvtz4zBS3RKTWA1e4iT",
    "5FWnMe1SwukS89JiYmFBLsjGuUT1ZNMbDHnYYs3bU3RpQH44",
    "5DbuZGMLbj8fadzm7c3jqKNk3pSUCqd6Pk5EkMrKHfwNJhbE",
    "5EUeg2ELCP3iC9euA2HRzFrkncdqQBnsd8G3DfmMMpcyDLMk",
    "5Ejb3KtoYz1MyqPtjMz9hf6Ry5U1X2vKexXjsF3E2KiViaid",
    "5GWz9Sc7fzV7dRCcVqHWzyXLP6KTYeHy8p1obRhLLPMtBSZ8",
    "5GsvwRxus6V4BVJZ3EDyXuDf6zv8tWNYKsBmNBonoRnKTtNu",
    "5Gv9rT6vFK2svS9gpZwfSANhFkqctnqT5UPEhLi142XbwC89",
    "5HMwngMUtKb6RspeF4LhT2WJXbCmQCt7QirUMq4hHnzLtQch",
    "5DJ9qg3Z5yP5kH7mtFxLyw9uXdT2FuaVbsq47zxeT1uj1Tii",
    "5Fnpzk28FENYvn8FSegWuBFMCJ7wXUJAFemNLQXQsB97rKoU",
    "5GMx4D8uAgmLPgV17toBNPQHMnqXuzWyQ41LSaQi52cgYL73",
    "5HgF5SQgSrCfN1Czww7ZNvnhgk66vfMpDfyZtP3P1Cf1edfQ",
    "5DyoSgvDtifyEGJnfY7cXAU4GiL9CfZVP36LEQK6wQvWcQjU",
    "5GZJKRffiNKSEinEa7kfFnAi3n6yr5jyoc8okxEDj9mmQoSE",
    "5DPtgUDomNAjwQ2Xd2UVmAMGkcR99Nk68FVyd53R9pQhRkxu",
    "5EPDPkGTdk85hAb9tr87sMYy6mfG2zUNic9MiSQhkqYX36Tm",
    "5CSkxVnUhUzvtMttZGAAAMf6Lstauy9QEX5a4Dyi8t9kbnAp",
    "5HmAtDVBPJYnHUXBnkr9NquqyuFiqSQdjEkGXfvUqS1PsdF3",
    "5HYrDTUmtC78H141muXdjveEemHTGvaCWFf28YxXDSaVC5zA",
    "5DXTou2DUXweJyw7zkWPp9js57GZwJAGvsrQFLcqdadPQrf7",
    "5H8izj776T7s5vJSH4T1E8S8s22pH6rJqE4YBvrb1Kf8RHvd",
    "5DecygRnp2isFBL34fRXMBdqbPot3FvEQdCi5cjZHouKJ5C4",
    "5DjuSuAFoC3Q7KfXDN135vb6uNGaQfDhtyQ4ne38noEC7jUh",
    "5ETmzgK3razdffc7u7egjijQbBdodrErkzqqX7xyAq44zksM",
    "5HoyonQEX3RnoCGTijGMRzq6miXPTQWpufrvxEa1PjxLbRBM",
    "5D2dxEMjytyQGNPW2KJXb6FJyX7djNUQQSkFenAGctGzGiJv",
    "5HMdRLkd7sHzxssjySTbgpiNcQo7dEdQQ7NjX1Nq23XYT1YK",
    "5ECobJjzT6pDEDwWx3kmhbuVgmPgNUzUjWHGecbetmdmwHin",
    "5C8Xcxy5fKgPSBHKbg5NPHwAH9pmgGnedappb1RgzXjRkMbB",
    "5EZMPQ8gL2N72eVj56JtmPQ4UEWya5sWFd2KipstsoxPGgkx",
    "5GE4oTNzDxVWqgiZjBrvSHjBKtoYq1HgU3nUkPQzC6pVmm5n",
    "5Dkwi349BTtrFyAKAtYaEqDCJY6e1kKPEmivwSxXaAcoumEm",
    "5EsgfPnzJ3gKJK1XSs7UX2RiVrRYepa9VxZ82bfmY2DkWPPB",
    "5ERSoM19TBK3YQGyy132pfvUoztSn7ZYduSNYhKa5Hc5ygpx",
    "5Fpbh1fjjYHjNizuZmtQHfB541jeHehAzhAWGq1zGEnBr4Wm",
    "5DxvMCxAcfnpgDdbGGfTRDyf3NY2uvwCo9NVjgruvwZdoufQ",
    "5CaXeiFdTeXjbCjkhceUpJLzqMv7bHNbDyfmnHJJPcKopiUM",
    "5H6fHYXCwKuogo6SheJS476yke96oYo6HTy3KAJ77shm9Ub4",
    "5CJGx2M5oqkZoGdCSHdWainZGzC59WNfjM8fR8WktM5jwRDp",
    "5GLRVLrcVvKYiywiBVPgPv2p9LEoieCxNts6etR4vUrapFep",
    "5F9BgrxMCx34727X6me1YoKdVYGe8MCmaJZQcDBT9UkBSwfF",
    "5C4hyzoUe23JnTxmknDwnNfd2do3UXxThvgezVhJNyy7aFQv",
    "5C4hwnD4adH5YHtA18jxBtrLgsbXC6jALSJhwDu1R2WHoGmb",
    "5F2Tf6Eff1VhStydf6DsxYgzxFQZfqQ7K2SAghBjN21Pivp6",
    "5DZsiPxSWbif9S7jfcrRtmFpyK1PY2T8bp3CWjXUrJ9MZSnw",
    "5DhunAWciCrCHFTQDqvLLyVnCwR3XcsfoWvAkS4rZgDyR9h7",
    "5E2E8engiW6NJKx21Lp4C1uwah8CnjEGCo2MfHDvSk5UntKY",
    "5GCByUKTkvxaDXfQCBYRzLHsbBL15rVrFM1ZZw4XFNUy2XLF",
    "5GnenZ8LnM2T3t2BX1myuq3uufCRNBUkpedTNPQc34HS9DQh",
    "5Hh5gX9P22f2b6LZ8NvVT9Fo8XqnLAmciLxfXeioapXnf8Ku",
    "5CZfMBPvJX5twqqDfg1esyXhaNQ2Y7qLZAEgkgHGTwRubLKa",
    "5CvaAWz33ptDzDKWi7ncnw7QEqoWbeGCFw1tiBoM7UYTRNgj",
    "5DPr9xtuFfWLS4fukX8ZmfSCK3d2sRncgnNNNwDpbwDxinFc",
    "5Dw3F1HMRWLKovX7bHbMhoVG3io1rsj5yQxx5Q2sLZ91zi3m",
    "5FKvdHequjtCP1F8PDkf5FGrTczbfddzfTc5Ns9QaiKLXnw8",
    "5Gjy67mW63oZBtw2zrffH1ZFEjAzEHwmNvHtRUYcsU5GsYc6",
    "5Ct2bUTQXqdu6uRSuKAn5dkjdGBFrujqwhNyFcQksdceLFcx",
    "5HSww4yAGUoHmKyWVrdAAsJgnR6NhXwdmEeUJMPFnquVyYSY",
    "5EvLXu3uFfR2xQFeF4dQH6WWf5DnGVTMYXCYbYUEQRqt6s7B",
    "5H9eTvgigw2755PbqavFETQuYoKskBijHVZR3CQz58VQ46Nn",
    "5HNc3dYhzbxxezHQTng93DnNFaHA6FmiGF4ZkqHhxRpwLpbz",
    "5GKPZLjofqmthLbkK1QdfAEqAkqphuhqDGyixXJwMGJXMQzT",
    "5HT56JXiwoziTzFuE4MwiaYSAAtnvqBDfSEJeF3yFRfxLZub",
    "5Ek2iqARKwShWtUnmoptcbGb7XR47u5xKB86D7H3rDQNarr8",
    "5Gzo3i5yLfPA2AGhv2B98SHNry2AiG5XrZP84nn76a9HXYAj",
    "5FHeVysfURH9t1ybExfWvNzHGZoyonngA6Rh8wVgcMubWABe",
    "5HdoZddrJPUiQz2GiJ8WJRJqo41MU9yoHCMbH8eftTTe33HZ",
    "5EvWBCYc8NSvLzC4Lb6Bg82MLe3rao1SHV6oM7um7ahFfQpQ",
    "5HDxjuSAfyL5Nwv4rxnqEhXjxVNyWKGQYsu8wBaKezDv9nz1",
    "5H3KfsGB4ubpBgM5pFzRpSeL8DeE5R5fsCqcZ2wNCKia7sWo",
    "5HYKTsBgWk7EsYqW9g1PBtVPXUJkqU9m5UvAMMaGVRDpgTFY",
    "5HYH2Ni4sN6LgHNMMePnVu537bzcFhWShg1Nf5mutVufngn8",
    "5DFhE2DH88sw2nmgFEyQMbpjaT6yhfxiKC2YEdZ64wKkCBee",
    "5GEF4afXCgfa8chriz62dBUqZ7uJ3FgQombTUGp1ZcTANKi7",
    "5ECFnptHKJE3xpDqiMAdCqUg5RC7XaEPzXj8ZRD9FbtnJ99A",
    "5GRBWbpS8HuxZGT67SjR9PdJKXGiLhjsRxzKX1iSfg5XfMk8",
    "5DF1JZFiKqDfGfpZ7YKBJVTWJ14sPtKWy1DYGvERVpfFfeDj",
    "5C7bKcM7JWusXQkGA5nJTe43rgUMvsySGjxzmiH7b3g5vbKw",
    "5H46zKdryWxEuVadrAGpGkYnd88Y88FP2ihHxEbYUZTg8Wd8",
    "5ELC8f7tWmNtsmdSezik2oGz3RkLLmSNuiFnhayHKP3JgTXe",
    "5CqYQPx9eoed8samBJprSBLYcHBCv14hW5ayZjDMZvZRrk8Y",
    "5FRAiTgML86bCo45CEq4yhMDEHjGuREaXuGsTD8uyfA2bhbu",
    "5DEzjRrP9AddsAppdgndvJSQew5uuXxRtNeSzXsmMDdgMfDt",
    "5Ci62egd4LGG6jDu7zLXb9Vs8EL23rzhMVibqVMbCHoYjnLw",
    "5FHmgCpDWuMxFwd6UexCmEspVzGSfyokykptJNt7bDdyyxu8",
    "5CPNZFDCt4ajx55pxPLVcKWzVX6HeqXMRRvX3CKq7LUKNHRS",
    "5FL8ncQ9DrZiFV1smJpe4aTGjsgrhBegMwkwLRbCuK9skPb1",
    "5C8UvspCiP1QY8uSaGAJ11Munnx2paFPgR5fQaJENcsJygeC",
    "5EkVDBbFPej3ofy9JK3ezF2YePJrJwDC3hjiaE3tzexbHjpE",
    "5GYgnCNk1iBrEzHPUpJs2TyxcvQFdU6HEXUjSuUBhT3hKR7G",
    "5C5DV8NZTwJENeDeK4XM8hjxpcgbEjFguFQSKALBW9DNt9qT",
    "5EF3UJ18JRV5bv365cD7HEKz8yFiDpMZfyXy5yXojAutYqTP",
    "5HRDbxY5vDi29VaSPYybniZH2dDME1YqEfgUnErm4NgQaWbr",
    "5CwWPiitGMCbAtdrfXPVJvPHJjyh3eLmdAwgXSXrmbZec7zn",
    "5GTnRyNtYunSUxWjwvgDHYC8AHFsc1NaCk5UWDeDrNHEznUT",
    "5G98GkBjUvzsN2s339k7ckod1LvAWKbozbhAEc1ZSHLaNTXN",
    "5HQoDjUQkFVkHVfnhZw2ibkkY6fbyd2YZpyPct5vfpuHKPFW",
    "5CDsLoAYy8LMbCcHaXRd5v5aTHurbV3iX6inzTu8TxDtHt6x",
    "5GpbZeLzWnxCLEJeGdWHAzUTB5GrERDzayAUCBtbSVfZPhzL",
    "5EhcjZtbw4mpWi3CEycPDbFc28rtsJsaSnzQyicz4nWuq77m",
    "5G9CyYKELLpbdUbsaHwCCA2o1FvHrKU9koCWT7rVBisXebLC",
    "5Eposw9wKpfCBMUq6K5WEVNQ84JotxfM3C3qFzeVHR44x2vo",
    "5GZbjVvLmm25x3tQj2Za6Y4hHoWRgeDTaKfh38G3DqH1PRJK",
    "5HGtYatWaN8n43Y9NZmwUtiL6o3PBxbdfmqWABWhMY54AbYT",
    "5G4BuhEoycAE7DFPxBh4AGxF2ZvrxXcuFyBD16keLVDoE8uY",
    "5CFuHrTAjc2YKuZ34YbZDaWA5bBVW22HYYPxshSG2vcFKeD1",
    "5DoPhw6nEuAGGTtcxatLcdKSgJpiL1kYncMLGBhTVXf5oiRo",
    "5DPw3QgJyhVJLe2LN97pyVxxepgTA6T8wbjDKsC3ccBZCimD",
    "5D5A2RYnauuyjH2ifChcQRxuUVByZgHsGwprzPRMGpoMRtNU",
    "5DJLjmw2jLnzSVMaWLUez46CbkmyfFkocQzpXinZm2zjZa4U",
    "5GuyQnD59Fxsgp5PqmrG3sujwTFW16UEZ5BUptMEmiQJ53s9",
    "5Gk4k7LQtYYgb11j6AYLCFNd6bqbZQSB9qz8U5J8VqtqNL6v",
    "5DXNomUYrALjoV8sW9DVvMNqQhpN2hf3bbdEb5oQ8i5C5SDc",
    "5ELxFAW374o1W7NnyLEjsStmfLqqUcUsCQ86ZCe27TF7HDjE",
    "5CwG68qrK14hCp5fmQHtxssn2w9TNVuCvhA6hoxUjHDdExYX",
    "5F1TihreBVD8e5JUq5V8UZ9eQhiK7sQBtuzf82MFwRG1mUUJ",
    "5EkEXmVfe47kbSUWDy5F6YJYRpnTKeUkFxeSkwgdyspa2Srt",
    "5HaqFf9mJEynJvohXoujDFVo79VkiE6CQnbnAgJfwjgx7wn4",
    "5GmwxZU4jSPjXecPcT8KbbSkkGQxrWMwJ7Hsp9v8zPQLhJ6s",
    "5CUeY1SQm5TocWno65f6guxLGzPSWu6iiMtxNmdax7ogKtz2",
    "5D52iHbCiSd6ysc9y2pwAakheTcXi3upTssNxM5g8bC6bPNN",
    "5HBYRrVKBrkgr1ehWkygjxytqo6s4pukAjCpUPzHiPWc3Ery",
    "5GREurqmNBKQ5GyHoaoa1ow81z4P9RHjYEvj9EogNgYdJY3i",
    "5E5JhQmcnEwaTrHDupRMtEYzqzgA3jhnLgb6eNA8e2gHMxDr",
    "5DUupGch16GJZVPETJUWuFXeVmoTQu6fQyz5kQ9TrUrisEUz",
    "5EbikMFsFbzcyZDCKLqWR89ZpuLs1Y5oy95pre6Rn9jFvfAC",
    "5Evsu5oGHPQZtXk4JgJ3h3LDy7UthXdHZP7SNF1cLNw2cvnD",
    "5FUV48sEUeBuPd9kqGU2DidwEd6dzwFeKVudDZLqytjqZJj9",
    "5FqEn9G7tnQUijZPH4seZ4pR89UYAfXDX74yKEAvxLoBeK84",
    "5GsgNgurSePiXKsvZoL7WkpvANNWenYpNENjLFLGAdhWeMch",
    "5DcjKtY51q7GzPm8vMVc3Au9asVxeZfhkWiMr8FCBYeQaBmm",
    "5CXTJ68WKSH3Pi6Wk5QZWdPYo4J8gDrgThDgcXq1HzAizFvX",
    "5C5SSNybv9HTMrH9xupMWDrkpSe67ikSWzm7q1kr26G1nYWg",
    "5CfD1sNKeGWS2Fhu8MWNXkYRvuZTgqNToFRyJYZxTRdKzgzY",
    "5HR3pZWQEYmVuyQZ1Wq17xwcYnA9mzmbZHfAy3hz3G84wjq9",
    "5Dk43Bxix5HHZkK3MgRkS3y8EsYko3darWLbh7DgscBUPfME",
}

REGISTRY_BYPASS_UIDS = {6}
REGISTRY_BYPASS_HOTKEYS = {"5FsREvyUXSZWYRqVyQLDdpYmZZPnkhZyW6HjooozKP1nQkwu"}


def is_registry_bypass(uid: int | None, hotkey: str | None) -> bool:
    if uid is None or not hotkey:
        return False
    hk = str(hotkey).strip()
    return uid in REGISTRY_BYPASS_UIDS and hk in REGISTRY_BYPASS_HOTKEYS


@dataclass
class Miner:
    uid: int
    hotkey: str
    model: Optional[str]
    revision: Optional[str]
    slug: Optional[str]
    chute_id: Optional[str]
    block: int
    element_id: Optional[str] = None
    registry_skip_reason: Optional[str] = None
    registry_skip_details: Optional[dict] = None


# ------------------------- HF gating & revision checks ------------------------- #
_HF_MODEL_GATING_CACHE: Dict[str, Tuple[bool, float]] = {}
_HF_GATING_TTL = 300  # seconds
_HF_MODEL_SIZE_CACHE: Dict[Tuple[str, str], Tuple[Optional[float], float]] = {}
_HF_MODEL_SIZE_TTL = 300  # seconds
_HF_ONNX_ONLY_CACHE: Dict[Tuple[str, str], Tuple[Optional[bool], float]] = {}
_HF_ONNX_ONLY_TTL = 300  # seconds
_CHUTES_FETCH_RETRIES = max(1, int(os.getenv("SV_REGISTRY_CHUTES_RETRIES", "2")))
_CHUTES_FETCH_BACKOFF_S = float(os.getenv("SV_REGISTRY_CHUTES_RETRY_BACKOFF_S", "0.5"))
_REGISTRY_COMMIT_BACKFILL_ENABLE = str(
    os.getenv("SV_REGISTRY_COMMIT_BACKFILL_ENABLE", "true")
).strip().lower() in ("1", "true", "yes", "on")
_REGISTRY_COMMIT_BACKFILL_ARCHIVE_ENDPOINT = os.getenv(
    "SV_REGISTRY_COMMIT_BACKFILL_ARCHIVE_ENDPOINT",
    "wss://archive.chain.opentensor.ai:443",
).strip()
_REGISTRY_COMMIT_BACKFILL_MAX_HOPS = max(
    1, int(os.getenv("SV_REGISTRY_COMMIT_BACKFILL_MAX_HOPS", "20"))
)
_REGISTRY_COMMIT_BACKFILL_CONCURRENCY = max(
    1, int(os.getenv("SV_REGISTRY_COMMIT_BACKFILL_CONCURRENCY", "1"))
)
_REGISTRY_COMMIT_BACKFILL_FIRST_BLOCK = max(
    0, int(os.getenv("SV_REGISTRY_COMMIT_BACKFILL_FIRST_BLOCK", "0"))
)
_REGISTRY_BACKFILL_INDEX_TIMEOUT_S = float(
    os.getenv("SV_REGISTRY_BACKFILL_INDEX_TIMEOUT_S", "12")
)


async def _hf_is_gated(model_id: str) -> Optional[bool]:
    url = f"https://huggingface.co/api/models/{model_id}"
    try:
        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.get(url) as r:
                if r.status == 200:
                    data = await r.json()
                    gated = bool(data.get("gated", False))
                    logger.debug("[HF] model=%s gated=%s", model_id, gated)
                    return gated
                logger.debug("[HF] model=%s status=%s", model_id, r.status)
    except Exception as e:
        logger.debug("[HF] is_gated error for %s: %s", model_id, e)
    return None


def _hf_revision_accessible(model_id: str, revision: Optional[str]) -> bool:
    if not revision:
        return True
    try:
        tok = os.getenv("HF_TOKEN")
        api = HfApi(token=tok) if tok else HfApi()
        api.repo_info(repo_id=model_id, repo_type="model", revision=revision)
        logger.debug("[HF] model=%s revision=%s accessible", model_id, revision)
        return True
    except Exception as e:
        logger.debug(
            "[HF] model=%s revision=%s NOT accessible: %s", model_id, revision, e
        )
        return False


async def _hf_gated_or_inaccessible(
    model_id: Optional[str], revision: Optional[str]
) -> Optional[bool]:
    if not model_id:
        logger.debug("[HF] no model id → treat as not eligible")
        return True
    now = time.time()
    cached = _HF_MODEL_GATING_CACHE.get(model_id)
    if cached and (now - cached[1]) < _HF_GATING_TTL:
        gated = cached[0]
        logger.debug("[HF] cache hit model=%s gated=%s", model_id, gated)
    else:
        gated = await _hf_is_gated(model_id)
        _HF_MODEL_GATING_CACHE[model_id] = (bool(gated) if gated is not None else False, now)
        logger.debug("[HF] cache set model=%s gated=%s", model_id, gated)

    if gated is True:
        logger.info("[HF] model=%s is gated", model_id)
        return True
    if not _hf_revision_accessible(model_id, revision):
        logger.info("[HF] model=%s revision inaccessible", model_id)
        return True
    return False


def _hf_repo_total_size_mb(model_id: str, revision: Optional[str]) -> Optional[float]:
    revision_key = str(revision or "")
    cache_key = (model_id, revision_key)
    now = time.time()
    cached = _HF_MODEL_SIZE_CACHE.get(cache_key)
    if cached and (now - cached[1]) < _HF_MODEL_SIZE_TTL:
        logger.debug(
            "[HF] size cache hit model=%s revision=%s size_mb=%s",
            model_id,
            revision_key,
            cached[0],
        )
        return cached[0]

    try:
        tok = os.getenv("HF_TOKEN")
        api = HfApi(token=tok) if tok else HfApi()
        total_bytes = 0
        for node in api.list_repo_tree(
            repo_id=model_id,
            repo_type="model",
            revision=revision,
            recursive=True,
            expand=True,
        ):
            size = getattr(node, "size", None)
            if isinstance(size, int) and size >= 0:
                total_bytes += size

        size_mb = total_bytes / (1024 * 1024)
        _HF_MODEL_SIZE_CACHE[cache_key] = (size_mb, now)
        logger.debug(
            "[HF] computed size model=%s revision=%s size_mb=%.2f",
            model_id,
            revision_key,
            size_mb,
        )
        return size_mb
    except Exception as e:
        logger.info(
            "[HF] failed to compute repo size model=%s revision=%s: %s",
            model_id,
            revision_key,
            e,
        )
        _HF_MODEL_SIZE_CACHE[cache_key] = (None, now)
        return None


def _hf_repo_has_only_onnx_models(
    model_id: str, revision: Optional[str]
) -> Optional[bool]:
    revision_key = str(revision or "")
    cache_key = (model_id, revision_key)
    now = time.time()
    cached = _HF_ONNX_ONLY_CACHE.get(cache_key)
    if cached and (now - cached[1]) < _HF_ONNX_ONLY_TTL:
        logger.debug(
            "[HF] onnx cache hit model=%s revision=%s onnx_only=%s",
            model_id,
            revision_key,
            cached[0],
        )
        return cached[0]

    try:
        tok = os.getenv("HF_TOKEN")
        api = HfApi(token=tok) if tok else HfApi()
        model_exts = (
            ".onnx",
            ".safetensors",
            ".bin",
            ".pt",
            ".pth",
            ".ckpt",
            ".h5",
            ".keras",
            ".pb",
            ".tflite",
            ".msgpack",
            ".gguf",
        )

        has_onnx = False
        found_non_onnx_model = False

        for node in api.list_repo_tree(
            repo_id=model_id,
            repo_type="model",
            revision=revision,
            recursive=True,
            expand=True,
        ):
            path = str(getattr(node, "path", "") or "").lower()
            if not path:
                continue
            if not path.endswith(model_exts):
                continue
            if path.endswith(".onnx"):
                has_onnx = True
                continue
            found_non_onnx_model = True
            break

        onnx_only = has_onnx and not found_non_onnx_model
        _HF_ONNX_ONLY_CACHE[cache_key] = (onnx_only, now)
        logger.debug(
            "[HF] onnx scan model=%s revision=%s has_onnx=%s non_onnx_model=%s",
            model_id,
            revision_key,
            has_onnx,
            found_non_onnx_model,
        )
        return onnx_only
    except Exception as e:
        logger.info(
            "[HF] failed to verify onnx-only model repo=%s revision=%s: %s",
            model_id,
            revision_key,
            e,
        )
        _HF_ONNX_ONLY_CACHE[cache_key] = (None, now)
        return None


# ------------------------------ Chutes helpers -------------------------------- #
class _ChutesInfo(dict):
    """Chutes metadata with non-sensitive diagnostics for the registry shard."""

    def __init__(self, data: Optional[dict], *, lookup_details: dict):
        super().__init__(data or {})
        self.lookup_details = lookup_details


async def _chutes_get_json(
    url: str, headers: Dict[str, str]
) -> tuple[Optional[dict], dict]:
    timeout = aiohttp.ClientTimeout(total=15)
    started_at = time.monotonic()
    try:
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.get(url, headers=headers) as r:
                if r.status != 200:
                    logger.debug("[Chutes] GET %s -> %s", url, r.status)
                    return None, {
                        "category": f"http_{r.status}",
                        "http_status": r.status,
                        "latency_ms": round((time.monotonic() - started_at) * 1000, 1),
                    }
                try:
                    data = await r.json()
                    if not isinstance(data, dict):
                        logger.debug(
                            "[Chutes] GET %s returned unexpected JSON type %s",
                            url,
                            type(data).__name__,
                        )
                        return None, {
                            "category": "invalid_payload_type",
                            "payload_type": type(data).__name__,
                            "latency_ms": round(
                                (time.monotonic() - started_at) * 1000, 1
                            ),
                        }
                    if not data:
                        logger.debug(
                            "[Chutes] GET %s returned an empty JSON object", url
                        )
                        return None, {
                            "category": "empty_response",
                            "latency_ms": round(
                                (time.monotonic() - started_at) * 1000, 1
                            ),
                        }
                    logger.debug("[Chutes] GET %s -> ok", url)
                    return data, {
                        "category": "success",
                        "http_status": r.status,
                        "latency_ms": round((time.monotonic() - started_at) * 1000, 1),
                    }
                except Exception as e:
                    logger.debug(
                        "[Chutes] JSON decode error for %s: %s: %r",
                        url,
                        type(e).__name__,
                        e,
                    )
                    return None, {
                        "category": "invalid_json",
                        "error_type": type(e).__name__,
                        "latency_ms": round((time.monotonic() - started_at) * 1000, 1),
                    }
    except Exception as e:
        logger.info("[Chutes] GET %s failed: %s: %r", url, type(e).__name__, e)
        if isinstance(e, (asyncio.TimeoutError, aiohttp.ServerTimeoutError)):
            category = "timeout"
        elif isinstance(e, aiohttp.ClientConnectionError):
            category = "network_error"
        elif isinstance(e, aiohttp.ClientError):
            category = "client_error"
        else:
            category = "unexpected_error"
        return None, {
            "category": category,
            "error_type": type(e).__name__,
            "latency_ms": round((time.monotonic() - started_at) * 1000, 1),
        }


async def fetch_chute_info(chute_id: str) -> Optional[dict]:
    started_at = time.monotonic()
    token = os.getenv("CHUTES_API_KEY", "")
    if not token or not chute_id:
        logger.debug("[Chutes] missing token or chute_id")
        category = "missing_api_key" if not token else "missing_chute_id"
        return _ChutesInfo(
            None,
            lookup_details={
                "category": category,
                "attempt_count": 0,
                "attempts": [],
                "total_latency_ms": round(
                    (time.monotonic() - started_at) * 1000, 1
                ),
            },
        )
    url = f"https://api.chutes.ai/chutes/{chute_id}"
    headers = {"Authorization": token}
    attempts: list[dict] = []

    for attempt in range(1, _CHUTES_FETCH_RETRIES + 1):
        data, attempt_details = await _chutes_get_json(url, headers=headers)
        attempts.append({"attempt": attempt, **attempt_details})
        if data:
            return _ChutesInfo(
                data,
                lookup_details={
                    "category": "success",
                    "attempt_count": len(attempts),
                    "attempts": attempts,
                    "total_latency_ms": round(
                        (time.monotonic() - started_at) * 1000, 1
                    ),
                },
            )
        if attempt < _CHUTES_FETCH_RETRIES:
            delay_s = _CHUTES_FETCH_BACKOFF_S * (2 ** (attempt - 1))
            logger.info(
                "[Chutes] retrying chute lookup chute_id=%s attempt=%s/%s in %.2fs",
                chute_id,
                attempt + 1,
                _CHUTES_FETCH_RETRIES,
                delay_s,
            )
            await asyncio.sleep(delay_s)
    return _ChutesInfo(
        None,
        lookup_details={
            "category": attempts[-1]["category"] if attempts else "unknown_error",
            "attempt_count": len(attempts),
            "attempts": attempts,
            "total_latency_ms": round((time.monotonic() - started_at) * 1000, 1),
        },
    )

def _pick_latest_miner_commit_for_element(
    arr,
    wanted_element_id: str | None,
    *,
    include_recovery: bool = True,
    recovery_hotkey: str | None = None,
):
    best_blk = None
    best_data = None
    best_obj = None

    for blk, data in arr:
        try:
            blk_i = int(blk)
        except Exception:
            continue

        try:
            obj = json.loads(data)
        except Exception:
            continue

        role = obj.get("role")
        if role != "miner" and not (
            include_recovery
            and wanted_element_id is not None
            and is_recovery_commit(
                obj,
                wanted_element_id,
                hotkey=recovery_hotkey,
            )
        ):
            continue

        committed_eid = obj.get("element_id")
        committed_eid = str(committed_eid).strip() if committed_eid is not None else None

        if wanted_element_id is not None and committed_eid != wanted_element_id:
            continue

        if best_blk is None or blk_i > best_blk:
            best_blk = blk_i
            best_data = data
            best_obj = obj

    return best_blk, best_data, best_obj


async def _find_miner_commit_via_archive_backfill(
    st_archive,
    *,
    netuid: int,
    hotkey: str,
    initial_arr,
    wanted_element_id: str,
    max_hops: int,
    first_block: int,
) -> tuple[int | None, dict | None]:
    if len(initial_arr or []) < 10:
        return None, None

    try:
        oldest_visible = min(int(x[0]) for x in initial_arr)
    except Exception:
        return None, None

    if oldest_visible < first_block:
        return None, None

    cursor = oldest_visible - 1
    prev_oldest = oldest_visible
    hops = 0

    while cursor >= first_block and hops < max_hops:
        try:
            hist = await get_revealed_commitments_by_hotkey(
                st_archive,
                netuid,
                hotkey,
                block=cursor,
            )
        except Exception as e:
            logger.debug(
                "[Registry] archive backfill error hk=%s block=%s: %s",
                hotkey,
                cursor,
                e,
            )
            return None, None

        hist = list(hist or [])
        if not hist:
            return None, None

        blk, _data, obj = _pick_latest_miner_commit_for_element(
            hist,
            wanted_element_id,
            include_recovery=True,
            recovery_hotkey=hotkey,
        )
        if obj is not None:
            return int(blk or 0), obj

        if len(hist) < 10:
            return None, None

        try:
            oldest_hist = min(int(x[0]) for x in hist)
        except Exception:
            return None, None
        if oldest_hist < first_block:
            return None, None
        if oldest_hist >= prev_oldest:
            return None, None

        prev_oldest = oldest_hist
        cursor = oldest_hist - 1
        hops += 1

    return None, None


def _build_miner_candidate(uid: int, hotkey: str, obj: dict, block: int) -> Miner | None:
    model = obj.get("model")
    revision = obj.get("revision")
    slug = obj.get("slug")
    chute_id = obj.get("chute_id")
    committed_eid = obj.get("element_id")
    committed_eid = str(committed_eid).strip() if committed_eid is not None else None
    if not slug:
        return None
    return Miner(
        uid=uid,
        hotkey=hotkey,
        model=model,
        revision=revision,
        slug=slug,
        chute_id=chute_id,
        block=int(block or 0),
        element_id=committed_eid,
    )


def _join_key_to_base(index_url: str, key_or_url: str) -> str:
    key_or_url = str(key_or_url or "").strip()
    if key_or_url.startswith("http://") or key_or_url.startswith("https://"):
        return key_or_url
    base = index_url.rsplit("/", 1)[0] + "/"
    if key_or_url.startswith("/"):
        u = urlparse(index_url)
        return f"{u.scheme}://{u.netloc}{key_or_url}"
    return urljoin(base, key_or_url)


async def _hotkeys_with_prior_scores_for_element(
    *,
    netuid: int,
    element_id: str,
) -> set[str] | None:
    """
    Return hotkeys that already appear in validator index entries for this element.
    Returns None on lookup failure (caller should fail-open).
    """
    try:
        validator_indexes = await get_validator_indexes_from_chain(netuid)
    except Exception as e:
        logger.debug("[Registry] unable to read validator indexes from chain: %s", e)
        return None
    if not validator_indexes:
        return None

    safe_elem = str(element_id or "").strip().replace("/", "_")
    if not safe_elem:
        return None
    elem_seg = f"/manako/{safe_elem}/"
    found: set[str] = set()
    timeout = aiohttp.ClientTimeout(total=_REGISTRY_BACKFILL_INDEX_TIMEOUT_S)

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for _validator_hk, index_url in validator_indexes.items():
                try:
                    async with session.get(index_url) as resp:
                        if resp.status != 200:
                            continue
                        idx = await resp.json()
                except Exception:
                    continue

                keys: list[str] = []
                if isinstance(idx, list):
                    keys = [_join_key_to_base(index_url, k) for k in idx if isinstance(k, str)]
                elif isinstance(idx, dict) and isinstance(idx.get("entries"), list):
                    for entry in idx.get("entries", []):
                        p = entry.get("path")
                        if isinstance(p, str):
                            keys.append(_join_key_to_base(index_url, p))

                for u in keys:
                    try:
                        path = urlparse(u).path
                    except Exception:
                        continue
                    if elem_seg not in path:
                        continue
                    parts = [p for p in path.split("/") if p]
                    try:
                        root_i = parts.index("manako")
                    except ValueError:
                        continue
                    if len(parts) <= root_i + 3:
                        continue
                    hk = parts[root_i + 3]
                    if hk:
                        found.add(hk)
    except Exception as e:
        logger.debug("[Registry] element score index lookup failed: %s", e)
        return None
    return found

# ---------------------------- Miner registry main ----------------------------- #
async def get_miners_from_registry(
    netuid: int,
    *,
    element_id: str | None = None,
    first_block: int | None = None,
    max_model_size_mb: float | None = None,
    onnx_only: bool | None = None,
    blacklisted_hotkeys: set[str] | None = None,
    compliance_failure_tuples: set[ComplianceFailureTuple] | None = None,
    inactive_miner_tuples: set[InactiveMinerTuple] | None = None,
) -> tuple[Dict[int, Miner], Dict[int, Miner]]:
    """
    Reads on-chain commitments, verifies HF gating/revision, optional HF repo size
    cap, optional ONNX-only model artifact policy, and Chutes slug; then returns
    at most one miner per model revision (earliest block wins).
    """
    settings = get_settings()
    mechid = settings.SCOREVISION_MECHID

    if blacklisted_hotkeys is None:
        blacklisted_hotkeys = set()
    if blacklisted_hotkeys:
        logger.info("[Registry] loaded %d blacklisted hotkeys", len(blacklisted_hotkeys))
    if compliance_failure_tuples is None and element_id is not None:
        compliance_failure_tuples = await fetch_compliance_failure_tuples()
    if compliance_failure_tuples:
        logger.info(
            "[Registry] loaded %d compliance failing tuple(s)",
            len(compliance_failure_tuples),
        )
    if inactive_miner_tuples is None and element_id is not None:
        inactive_miner_tuples = await fetch_inactive_miner_tuples()
    if inactive_miner_tuples:
        logger.info("[Registry] loaded %d inactive miner tuple(s)", len(inactive_miner_tuples))

    try:
        st = await get_subtensor()
    except Exception as e:
        logger.warning(
            "[Registry] failed to initialize subtensor (netuid=%s mechid=%s): %s",
            netuid,
            mechid,
            e,
        )
        reset_subtensor()
        return {}, {}

    logger.info(
        "[Registry] extracting candidates (netuid=%s mechid=%s element_id=%s)",
        netuid,
        mechid,
        element_id,
    )

    try:
        meta = await st.metagraph(netuid, mechid=mechid)
        commits = await get_all_revealed_commitments(st, netuid)
    except Exception as e:
        logger.warning("[Registry] error while fetching metagraph/commitments: %s", e)
        reset_subtensor()
        return {}, {}

    # 1) Extract candidates (uid -> Miner)
    candidates: Dict[int, Miner] = {}
    skipped: Dict[int, Miner] = {}
    wanted = str(element_id).strip() if element_id is not None else None
    resolved_first_block = (
        int(first_block)
        if first_block is not None
        else _REGISTRY_COMMIT_BACKFILL_FIRST_BLOCK
    )
    unresolved_for_backfill: list[tuple[int, str, list]] = []
    unresolved_for_recovery: list[tuple[int, str, int]] = []
    for uid, hk in enumerate(meta.hotkeys):
        bypass_registry_checks = is_registry_bypass(uid, hk)
        if hk in blacklisted_hotkeys and not bypass_registry_checks:
            logger.debug("[Registry] skipping blacklisted hotkey=%s", hk)
            continue
        if hk in blacklisted_hotkeys and bypass_registry_checks:
            logger.info("[Registry] uid=%s hotkey=%s bypassed blacklist", uid, hk)
        arr = commits.get(hk)
        if not arr:
            continue
        best_blk, _best_data, obj = _pick_latest_miner_commit_for_element(arr, wanted)
        if obj is None and wanted is not None:
            unresolved_for_backfill.append((uid, hk, list(arr)))
            continue
        if obj is None:
            continue

        if is_recovery_commit(obj, wanted, hotkey=hk):
            if wanted is not None:
                unresolved_for_recovery.append((uid, hk, int(best_blk or 0)))
            continue

        cand = _build_miner_candidate(uid, hk, obj, int(best_blk or 0))
        if cand is not None:
            if is_inactive_miner_tuple(
                inactive_miner_tuples,
                hotkey=cand.hotkey,
                element_id=cand.element_id,
                commit_block=cand.block,
            ):
                logger.info(
                    "[Registry] uid=%s hotkey=%s element_id=%s "
                    "commit_block=%s ignored: inactive miner tuple",
                    uid,
                    cand.hotkey,
                    cand.element_id,
                    cand.block,
                )
                continue
            if is_compliance_tuple_failed(
                compliance_failure_tuples,
                hotkey=cand.hotkey,
                element_id=cand.element_id,
                commit_block=cand.block,
            ):
                cand.registry_skip_reason = "compliance_failed_tuple"
                skipped[uid] = cand
                logger.info(
                    "[Registry] uid=%s hotkey=%s element_id=%s commit_block=%s skipped: compliance failed tuple",
                    uid,
                    cand.hotkey,
                    cand.element_id,
                    cand.block,
                )
                continue
            candidates[uid] = cand

    if wanted is not None and unresolved_for_recovery:
        try:
            validator_indexes = await get_validator_indexes_from_chain(netuid)
            recovered = await recover_commitments_from_shards(
                {(hk, wanted) for _uid, hk, _recovery_block in unresolved_for_recovery},
                validator_indexes,
                recovery_blocks={
                    (hk, wanted): block
                    for _uid, hk, block in unresolved_for_recovery
                },
            )
            for uid, hk, recovery_block in unresolved_for_recovery:
                recovered_commitment = recovered.get((hk, wanted))
                if recovered_commitment is None:
                    logger.warning(
                        "[Registry] recovery unresolved uid=%s hotkey=%s element_id=%s "
                        "recovery_block=%s: no valid matching public shard",
                        uid,
                        hk,
                        wanted,
                        recovery_block,
                    )
                    continue
                if not is_timely_recovered_commitment(
                    recovered_commitment, recovery_block
                ):
                    logger.info(
                        "[Registry] expired recovery uid=%s hotkey=%s element_id=%s recovery_block=%s shard_block=%s",
                        uid, hk, wanted, recovery_block, recovered_commitment.shard_block,
                    )
                    continue
                cand = _build_miner_candidate(
                    uid,
                    hk,
                    recovered_commitment.as_miner_commitment(hk),
                    recovered_commitment.commit_block,
                )
                if cand is None:
                    continue
                if is_inactive_miner_tuple(
                    inactive_miner_tuples,
                    hotkey=cand.hotkey,
                    element_id=cand.element_id,
                    commit_block=cand.block,
                ):
                    logger.info(
                        "[Registry] recovered uid=%s hotkey=%s element_id=%s "
                        "commit_block=%s ignored: inactive miner tuple",
                        uid,
                        cand.hotkey,
                        cand.element_id,
                        cand.block,
                    )
                    continue
                if is_compliance_tuple_failed(
                    compliance_failure_tuples,
                    hotkey=cand.hotkey,
                    element_id=cand.element_id,
                    commit_block=cand.block,
                ):
                    cand.registry_skip_reason = "compliance_failed_tuple"
                    skipped[uid] = cand
                    continue
                candidates[uid] = cand
                logger.info(
                    "[Registry] recovered uid=%s hotkey=%s element_id=%s "
                    "original_commit_block=%s from shard_block=%s",
                    uid,
                    hk,
                    wanted,
                    cand.block,
                    recovered_commitment.shard_block,
                )
        except Exception as e:
            logger.warning("[Registry] commitment recovery disabled due to error: %s", e)

    if (
        wanted is not None
        and _REGISTRY_COMMIT_BACKFILL_ENABLE
        and unresolved_for_backfill
        and _REGISTRY_COMMIT_BACKFILL_ARCHIVE_ENDPOINT
    ):
        scored_hotkeys = await _hotkeys_with_prior_scores_for_element(
            netuid=netuid,
            element_id=wanted,
        )
        if scored_hotkeys is not None:
            before = len(unresolved_for_backfill)
            unresolved_for_backfill = [
                (uid_i, hk_i, arr_i)
                for (uid_i, hk_i, arr_i) in unresolved_for_backfill
                if hk_i in scored_hotkeys
            ]
            logger.info(
                "[Registry] backfill prefilter by score index element=%s kept=%d/%d unresolved hotkeys",
                wanted,
                len(unresolved_for_backfill),
                before,
            )
        if not unresolved_for_backfill:
            logger.info("[Registry] no unresolved hotkeys left after score-index prefilter")
        else:
            logger.info(
                "[Registry] archive backfill enabled for element=%s unresolved_hotkeys=%d endpoint=%s",
                wanted,
                len(unresolved_for_backfill),
                _REGISTRY_COMMIT_BACKFILL_ARCHIVE_ENDPOINT,
            )
            st_archive = None
            try:
                st_archive = AsyncSubtensor(
                    network=_REGISTRY_COMMIT_BACKFILL_ARCHIVE_ENDPOINT
                )
                await asyncio.wait_for(st_archive.initialize(), timeout=20.0)
                sem = asyncio.Semaphore(_REGISTRY_COMMIT_BACKFILL_CONCURRENCY)

                async def _resolve_one(uid_hk_arr: tuple[int, str, list]):
                    uid_i, hk_i, arr_i = uid_hk_arr
                    async with sem:
                        blk_i, obj_i = await _find_miner_commit_via_archive_backfill(
                            st_archive,
                            netuid=netuid,
                            hotkey=hk_i,
                            initial_arr=arr_i,
                            wanted_element_id=wanted,
                            max_hops=_REGISTRY_COMMIT_BACKFILL_MAX_HOPS,
                            first_block=resolved_first_block,
                        )
                    return uid_i, hk_i, blk_i, obj_i

                results = await asyncio.gather(
                    *[_resolve_one(item) for item in unresolved_for_backfill],
                    return_exceptions=True,
                )

                resolved_archive_commits: list[tuple[int, str, int, dict]] = []
                archived_recoveries: list[tuple[int, str, int]] = []
                for item in results:
                    if isinstance(item, Exception):
                        logger.debug("[Registry] archive backfill worker failed: %s", item)
                        continue
                    uid_i, hk_i, blk_i, obj_i = item
                    if obj_i is None or blk_i is None:
                        continue

                    if is_recovery_commit(obj_i, wanted, hotkey=hk_i):
                        archived_recoveries.append((uid_i, hk_i, int(blk_i)))
                        continue
                    resolved_archive_commits.append((uid_i, hk_i, int(blk_i), obj_i))

                if archived_recoveries:
                    try:
                        validator_indexes = await get_validator_indexes_from_chain(netuid)
                        recovered = await recover_commitments_from_shards(
                            {(hk_i, wanted) for _uid, hk_i, _block in archived_recoveries},
                            validator_indexes,
                            recovery_blocks={
                                (hk_i, wanted): block
                                for _uid, hk_i, block in archived_recoveries
                            },
                        )
                        for uid_i, hk_i, recovery_block in archived_recoveries:
                            recovered_commitment = recovered.get((hk_i, wanted))
                            if recovered_commitment is None:
                                logger.warning(
                                    "[Registry] archive recovery unresolved uid=%s hotkey=%s "
                                    "element_id=%s recovery_block=%s",
                                    uid_i,
                                    hk_i,
                                    wanted,
                                    recovery_block,
                                )
                                continue
                            if not is_timely_recovered_commitment(
                                recovered_commitment, recovery_block
                            ):
                                logger.info(
                                    "[Registry] expired archive recovery uid=%s hotkey=%s element_id=%s recovery_block=%s shard_block=%s",
                                    uid_i, hk_i, wanted, recovery_block, recovered_commitment.shard_block,
                                )
                                continue
                            resolved_archive_commits.append(
                                (
                                    uid_i,
                                    hk_i,
                                    recovered_commitment.commit_block,
                                    recovered_commitment.as_miner_commitment(hk_i),
                                )
                            )
                            logger.info(
                                "[Registry] archive recovered uid=%s hotkey=%s element_id=%s "
                                "original_commit_block=%s recovery_block=%s",
                                uid_i,
                                hk_i,
                                wanted,
                                recovered_commitment.commit_block,
                                recovery_block,
                            )
                    except Exception as e:
                        logger.warning("[Registry] archive recovery disabled due to error: %s", e)

                added = 0
                for uid_i, hk_i, blk_i, obj_i in resolved_archive_commits:
                    cand = _build_miner_candidate(uid_i, hk_i, obj_i, int(blk_i))
                    if cand is not None:
                        if is_inactive_miner_tuple(
                            inactive_miner_tuples,
                            hotkey=cand.hotkey,
                            element_id=cand.element_id,
                            commit_block=cand.block,
                        ):
                            logger.info(
                                "[Registry] uid=%s hotkey=%s element_id=%s "
                                "commit_block=%s ignored: inactive miner tuple",
                                uid_i,
                                cand.hotkey,
                                cand.element_id,
                                cand.block,
                            )
                            continue
                        if is_compliance_tuple_failed(
                            compliance_failure_tuples,
                            hotkey=cand.hotkey,
                            element_id=cand.element_id,
                            commit_block=cand.block,
                        ):
                            cand.registry_skip_reason = "compliance_failed_tuple"
                            skipped[uid_i] = cand
                            logger.info(
                                "[Registry] uid=%s hotkey=%s element_id=%s commit_block=%s skipped: compliance failed tuple",
                                uid_i,
                                cand.hotkey,
                                cand.element_id,
                                cand.block,
                            )
                            continue
                        candidates[uid_i] = cand
                        added += 1
                logger.info("[Registry] archive backfill added %d candidate(s)", added)
            except Exception as e:
                logger.warning("[Registry] archive backfill disabled due to error: %s", e)
            finally:
                if st_archive is not None and hasattr(st_archive, "close"):
                    try:
                        await st_archive.close()
                    except Exception:
                        pass

    logger.info("[Registry] %d on-chain candidates", len(candidates))
    if not candidates:
        logger.warning("[Registry] No on-chain candidates")
        return {}, skipped

    def _mark_skipped(
        uid: int, miner: Miner, reason: str, details: Optional[dict] = None
    ) -> None:
        miner.registry_skip_reason = reason
        miner.registry_skip_details = details
        skipped[uid] = miner

    # 2) Filter by HF gating/inaccessible + Chutes slug/revision checks
    filtered: Dict[int, Miner] = {}
    for uid, m in candidates.items():
        if is_registry_bypass(uid, m.hotkey):
            logger.info("[Registry] uid=%s hotkey=%s bypassed registry filters", uid, m.hotkey)
            filtered[uid] = m
            continue

        gated = await _hf_gated_or_inaccessible(m.model, m.revision)
        if gated is True:
            logger.info("[Registry] uid=%s slug=%s skipped: HF gated/inaccessible", uid, m.slug)
            _mark_skipped(uid, m, "hf_gated_or_revision_inaccessible")
            continue
        if max_model_size_mb is not None and max_model_size_mb > 0:
            if not m.model:
                logger.info(
                    "[Registry] uid=%s slug=%s skipped: missing HF model id for size check",
                    uid,
                    m.slug,
                )
                _mark_skipped(uid, m, "missing_hf_model_id_for_size_check")
                continue
            model_size_mb = _hf_repo_total_size_mb(m.model, m.revision)
            if model_size_mb is None:
                logger.info(
                    "[Registry] uid=%s slug=%s skipped: unable to resolve HF repo size",
                    uid,
                    m.slug,
                )
                _mark_skipped(uid, m, "hf_repo_size_unresolved")
                continue
            if model_size_mb > max_model_size_mb:
                logger.info(
                    "[Registry] uid=%s slug=%s skipped: HF repo size %.2fMB exceeds max %.2fMB",
                    uid,
                    m.slug,
                    model_size_mb,
                    max_model_size_mb,
                )
                _mark_skipped(
                    uid,
                    m,
                    f"hf_repo_size_exceeds_max:{model_size_mb:.2f}>{max_model_size_mb:.2f}",
                )
                continue

        if onnx_only is True:
            if not m.model:
                logger.info(
                    "[Registry] uid=%s slug=%s skipped: missing HF model id for onnx check",
                    uid,
                    m.slug,
                )
                _mark_skipped(uid, m, "missing_hf_model_id_for_onnx_check")
                continue
            model_is_onnx_only = _hf_repo_has_only_onnx_models(m.model, m.revision)
            if model_is_onnx_only is not True:
                logger.info(
                    "[Registry] uid=%s slug=%s skipped: HF repo is not onnx-only",
                    uid,
                    m.slug,
                )
                _mark_skipped(uid, m, "hf_repo_not_onnx_only")
                continue

        ok = True
        chute_reason = None
        chute_lookup_details = None
        if m.chute_id:
            try:
                info = await fetch_chute_info(m.chute_id)
                chute_lookup_details = getattr(info, "lookup_details", None)
            except Exception as e:
                logger.info("[Registry] uid=%s slug=%s: Chutes lookup error: %s", uid, m.slug, e)
                info = None
                chute_lookup_details = {
                    "category": "unexpected_error",
                    "attempt_count": 0,
                    "attempts": [],
                    "error_type": type(e).__name__,
                }
            if not info:
                lookup_category = (
                    chute_lookup_details.get("category")
                    if isinstance(chute_lookup_details, dict)
                    else "unknown_error"
                )
                logger.info(
                    "[Registry] uid=%s slug=%s: Chutes unfetched (%s)",
                    uid,
                    m.slug,
                    lookup_category,
                )
                ok = False
                chute_reason = "chutes_unfetched"
            else:
                slug_chutes = (info.get("slug") or "").strip()
                if slug_chutes and slug_chutes != (m.slug or ""):
                    ok = False
                    chute_reason = f"chutes_slug_mismatch:{slug_chutes}!={m.slug or ''}"
                    logger.info(
                        "[Registry] uid=%s: slug mismatch (chutes=%s, commit=%s)",
                        uid,
                        slug_chutes,
                        m.slug,
                    )
                ch_rev = info.get("revision")
                if ch_rev and m.revision and str(ch_rev) != str(m.revision):
                    ok = False
                    chute_reason = f"chutes_revision_mismatch:{ch_rev}!={m.revision}"
                    logger.info(
                        "[Registry] uid=%s: revision mismatch (chutes=%s, commit=%s)",
                        uid,
                        ch_rev,
                        m.revision,
                    )

        if ok:
            filtered[uid] = m
        else:
            details = None
            if chute_lookup_details is not None:
                details = {"chutes_lookup": chute_lookup_details}
            _mark_skipped(
                uid,
                m,
                chute_reason or "chutes_validation_failed",
                details,
            )

    logger.info("[Registry] %d miners after filtering", len(filtered))
    if not filtered:
        logger.warning("[Registry] Filter produced no eligible miners")
        return {}, skipped

    # 3) De-duplicate by model revision: keep earliest block per pair (stable)
    best_by_model_revision: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for uid, m in filtered.items():
        if not m.model and is_registry_bypass(uid, m.hotkey):
            dedup_key = (f"__bypass_uid_{uid}", "")
        elif m.model:
            dedup_key = (m.model, m.revision or "")
        else:
            continue
        blk = m.block if isinstance(m.block, int) else (int(m.block) if m.block is not None else (2**63 - 1))
        prev = best_by_model_revision.get(dedup_key)
        if prev is None or blk < prev[0]:
            best_by_model_revision[dedup_key] = (blk, uid)

    keep_uids = {uid for _, uid in best_by_model_revision.values()}
    kept = {uid: filtered[uid] for uid in keep_uids if uid in filtered}
    dedup_skipped = {}
    for uid, miner in filtered.items():
        if uid in keep_uids:
            continue
        winner = best_by_model_revision.get((miner.model or "", miner.revision or ""))
        if winner is not None:
            winner_blk, winner_uid = winner
            miner.registry_skip_reason = (
                f"dedup_by_model_revision_kept_uid:{winner_uid}_block:{winner_blk}"
            )
        else:
            miner.registry_skip_reason = "dedup_by_model_revision"
        dedup_skipped[uid] = miner
    skipped.update(dedup_skipped)
    logger.info("[Registry] %d miners kept after de-dup by model revision", len(kept))
    logger.info("[Registry] %d miners skipped", len(skipped))

    return kept, skipped
