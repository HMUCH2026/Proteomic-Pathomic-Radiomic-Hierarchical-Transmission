SEED <- 20260816L
KNN_K <- 5L
MIN_SIZE <- 16L
MAX_SIZE <- 200L
N_PERM <- 1000L

read_data <- function(file, key) {
  d <- read.csv(file, check.names=FALSE, stringsAsFactors=FALSE, fileEncoding="UTF-8-BOM",
                colClasses=setNames("character", key))
  if (!key %in% names(d) || anyNA(d[[key]]) || any(!nzchar(d[[key]])))
    stop("Invalid identifier column in ", file)
  d
}

prepare <- function(folder, clinical) {
  a <- read_data(file.path(folder,"abundance_long.csv"),"case_id")
  map <- read_data(file.path(folder,"protein_gene_mapping.csv"),"protein_id")
  if (anyDuplicated(map$protein_id) || !"batch" %in% names(clinical))
    stop("Unique protein identifiers and batch labels required")
  a$gene <- map$gene_symbol[match(a$protein_id,map$protein_id)]
  ids <- unique(a$case_id)
  if (!all(ids %in% clinical$case_id)) stop("Unmatched proteomics identifiers")
  a <- a[!is.na(a$gene) & nzchar(a$gene),]
  a$abundance[!is.finite(a$abundance) | a$abundance <= 0] <- NA_real_
  lapply(c("training","external1"), function(cohort) {
    s <- clinical[clinical$case_id %in% ids & clinical$cohort==cohort,]
    z <- a[a$case_id %in% s$case_id,]
    d <- aggregate(z["abundance"], z[c("gene","case_id")],
                   function(v) if (all(is.na(v))) NA_real_ else median(v,na.rm=TRUE))
    genes <- sort(unique(d$gene))
    x <- matrix(NA_real_,length(genes),nrow(s),dimnames=list(genes,s$case_id))
    x[cbind(match(d$gene,genes),match(d$case_id,s$case_id))] <- d$abundance
    x <- log2(x[rowMeans(!is.na(x))>=.70,,drop=FALSE])
    if (!nrow(x) || any(colSums(!is.na(x))==0)) stop("Insufficient protein coverage")
    if (anyNA(x)) x <- impute::impute.knn(x,k=KNN_K,rowmax=1,colmax=1,rng.seed=SEED)$data
    x <- sweep(x,2,apply(x,2,median),"-")
    batch <- factor(s$batch)
    if (anyNA(batch) || any(table(batch)<2L)) stop("Invalid batch membership")
    if (!identical(colnames(x),s$case_id) || !all(s$pCR %in% c(0,1)))
      stop("Check proteomic sample order and pCR labels")
    if (nlevels(batch)>1L) {
      design <- model.matrix(~ pCR, data=s)
      adjust <- model.matrix(~ batch + pCR, data=s)
      if (qr(adjust)$rank < ncol(adjust)) stop("pCR is confounded with acquisition batch")
      x <- sva::ComBat(x,batch,mod=design,par.prior=TRUE,prior.plots=FALSE)
    }
    x
  })
}

expression_matrices <- function(folder,clinical) {
  path <- file.path(folder,"protein.csv")
  key <- names(read.csv(path, nrows=0, check.names=FALSE, fileEncoding="UTF-8-BOM"))[1]
  if (!key %in% c("gene_symbol","case_id")) stop("First protein column must be gene_symbol or case_id")
  d <- read_data(path,key)
  if (anyDuplicated(d[[key]]) || anyDuplicated(names(d)) || any(!nzchar(names(d))))
    stop("Expected unique gene symbols and patient IDs")
  x <- as.matrix(d[,-1,drop=FALSE])
  storage.mode(x) <- "double"
  rownames(x) <- d[[key]]
  if (key=="case_id") x <- t(x)
  groups <- clinical$cohort[match(colnames(x),clinical$case_id)]
  if (!all(groups %in% c("training","external1"))) stop("Unexpected protein cohort")
  lapply(c("training","external1"),function(k) {
    ids <- clinical$case_id[clinical$cohort==k & clinical$case_id %in% colnames(x)]
    v <- x[,ids,drop=FALSE]
    v[rowSums(!is.na(v))>0,,drop=FALSE]
  })
}

hallmark <- function(file) {
  if (file=="MSigDB") {
    url <- paste0("https://data.broadinstitute.org/gsea-msigdb/msigdb/release/",
                  "2026.1.Hs/h.all.v2026.1.Hs.symbols.gmt")
    response <- tryCatch(curl::curl_fetch_memory(url,handle=curl::new_handle(timeout=60)),
      error=function(e) stop("MSigDB unavailable. Supply --gmt h.all.v2026.1.Hs.symbols.gmt"))
    if (response$status_code!=200L) stop("MSigDB request failed. Supply --gmt for offline use.")
    lines <- strsplit(rawToChar(response$content),"\n",fixed=TRUE)[[1]]
  } else {
    lines <- readLines(file,warn=FALSE)
  }
  parts <- strsplit(sub("\r$","",lines),"\t",fixed=TRUE)
  if (any(lengths(parts)<3L)) stop("Invalid GMT records")
  names(parts) <- vapply(parts, function(z) z[1], character(1))
  if (anyDuplicated(names(parts)) || !all(startsWith(names(parts),"HALLMARK_")) ||
      length(parts)!=50L) stop("Expected the full human Hallmark collection")
  lapply(parts, function(v) v[-c(1,2)])
}

gene_sets <- function(file,genes) {
  sets <- lapply(hallmark(file),function(v) intersect(v,genes))
  sets <- sets[lengths(sets)>=MIN_SIZE & lengths(sets)<=MAX_SIZE]
  if (!length(sets)) stop("No gene sets meet the size criteria")
  sets
}

scores <- function(x,sets) {
  param <- GSVA::ssgseaParam(x,sets,minSize=MIN_SIZE,maxSize=MAX_SIZE,
                             alpha=.25,normalize=TRUE)
  as.matrix(GSVA::gsva(param,verbose=FALSE,BPPARAM=BiocParallel::SerialParam()))
}

reduce_vif <- function(z,keep) {
  while (length(keep)>1) {
    a <- t(z[keep,,drop=FALSE])
    v <- sapply(seq_along(keep),function(i) {
      y <- a[,i]
      e <- lm.fit(cbind(1,a[,-i,drop=FALSE]),y)$residuals
      sum((y-mean(y))^2)/sum(e^2)
    })
    if (max(v)<5) break
    keep <- keep[-which.max(v)]
  }
  keep
}

screen <- function(x,y,sets,links) {
  ranks <- rowMeans(x[,y==1,drop=FALSE])-rowMeans(x[,y==0,drop=FALSE])
  ranks <- ranks[order(-ranks,names(ranks))]
  g <- as.data.frame(clusterProfiler::GSEA(ranks,TERM2GENE=links,minGSSize=MIN_SIZE,
      maxGSSize=MAX_SIZE,nPerm=N_PERM,by="fgsea",pvalueCutoff=1,pAdjustMethod="BH",
      seed=TRUE,verbose=FALSE))
  if (!nrow(g)) stop("GSEA returned no estimable pathways")
  raw <- scores(x,sets)
  if (!identical(colnames(raw),colnames(x))) stop("ssGSEA patient order changed")
  center <- rowMeans(raw)
  spread <- apply(raw,1,sd)
  if (any(!is.finite(spread) | spread<=0)) stop("Constant pathway score")
  z <- sweep(sweep(raw,1,center,"-"),1,spread,"/")
  p <- apply(z,1,function(v) wilcox.test(v[y==1],v[y==0],exact=FALSE,alternative="two.sided")$p.value)
  ix <- match(names(p),g$ID)
  tests <- data.frame(pathway=names(p),NES=g$NES[ix],gsea_q=g$p.adjust[ix],
                      ssgsea_p=p,ssgsea_q=p.adjust(p,"BH"))
  sig <- is.finite(tests$gsea_q) & tests$gsea_q<.05 & is.finite(tests$ssgsea_q) & tests$ssgsea_q<.05
  selected <- tests$pathway[sig]
  keep <- reduce_vif(z,selected)
  tests$retained <- tests$pathway %in% keep
  list(z=z[keep,,drop=FALSE],tests=tests,center=center,spread=spread)
}

emit <- function(object) {
  payload <- jsonlite::toJSON(object,digits=NA,na="null",dataframe="rows",matrix="rowmajor")
  cat("@RESULT@",payload,"\n",sep="")
  flush(stdout())
}

pack <- function(ids,y,z) {
  list(ids=unname(ids),outcome=unname(y),columns=as.character(rownames(z)),
       values=if(nrow(z)) unname(t(z)) else list())
}

main <- function(args) {
  packages <- c("jsonlite","BiocParallel","GSVA","clusterProfiler","fgsea")
  if (args[2]=="MSigDB") packages <- c(packages,"curl")
  if (args[3]=="raw") packages <- c(packages,"impute","sva")
  for (p in packages) {
    if (!requireNamespace(p,quietly=TRUE)) stop("Required R package missing: ",p)
  }
  folder <- args[1]
  clinical <- read_data(file.path(folder,"clinical.csv"),"case_id")
  if (anyDuplicated(clinical$case_id)) stop("Duplicate patient identifiers")
  pair <- if (args[3]=="raw") prepare(folder,clinical) else expression_matrices(folder,clinical)
  train <- pair[[1]]
  test <- pair[[2]]
  if (ncol(train)!=152 || ncol(test)!=86 || any(!is.finite(train)) || any(!is.finite(test)))
    stop("Expected complete expression matrices for 152 training and 86 external patients")
  labels <- function(z) clinical$pCR[match(colnames(z),clinical$case_id)]
  y <- labels(train)
  if (!setequal(y,c(0,1))) stop("Both pCR outcomes required")
  sets <- gene_sets(args[2],rownames(train))
  links <- do.call(rbind,lapply(names(sets),function(k) data.frame(term=k,gene=sets[[k]])))
  BiocParallel::register(BiocParallel::SerialParam())
  set.seed(SEED)
  fit <- screen(train,y,sets,links)
  keep <- rownames(fit$z)
  if (!length(keep)) stop("No retained pathways")
  missing <- setdiff(unique(unlist(sets[keep])),rownames(test))
  if (length(missing)) stop("External data missing ",length(missing)," genes in retained pathways")
  ext <- scores(test,sets)[keep,,drop=FALSE]
  if (!identical(colnames(ext),colnames(test))) stop("External ssGSEA patient order changed")
  ext <- sweep(sweep(ext,1,fit$center[keep],"-"),1,fit$spread[keep],"/")
  fit$tests$score_mean <- fit$center[fit$tests$pathway]
  fit$tests$score_sd <- fit$spread[fit$tests$pathway]
  emit(list(train=pack(colnames(train),y,fit$z),external=pack(colnames(test),labels(test),ext),tests=fit$tests))
  strata <- split(seq_along(y),y)
  for (b in seq_len(as.integer(args[4]))) {
    set.seed(SEED+b)
    ix <- unlist(lapply(strata,function(k) k[sample.int(length(k),length(k),replace=TRUE)]),use.names=FALSE)
    x <- train[,ix,drop=FALSE]
    colnames(x) <- paste0("row_",seq_along(ix))
    res <- screen(x,y[ix],sets,links)
    draw <- pack(colnames(train)[ix],y[ix],res$z)
    g <- res$tests
    sig <- is.finite(g$gsea_q) & g$gsea_q < .05 & is.finite(g$NES)
    draw$enrichment <- g[sig,c("pathway","NES"),drop=FALSE]
    emit(draw)
  }
}
if (sys.nframe()==0L) main(commandArgs(trailingOnly=TRUE))
